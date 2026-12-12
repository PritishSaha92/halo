"""Run the selected action on ordinary questions, then join grader keys after release."""

import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

from competition.verification.generation.grading import grade
from competition.verification.generation.journal import Journal, blank_outcome, joined_search
from competition.verification.generation.model import digest, settings
from competition.verification.generation.runner import BranchRunner, read_by_id
from eval.calibration import (
    ASSIGNMENTS_SHA256,
    DEFAULT_ASSIGNMENTS,
    GENERATION_SEED,
    load_assignments,
    load_isotonic,
    pinned_bytes,
)
from eval.paired import ACTIONS, FAMILIES, calibrated_release, validate_records
from eval.production import SPLIT_MANIFEST, frozen_score

DATA_RECEIPT = Path(__file__).resolve().parents[1] / "competition/verification/data/artifacts.json"
LIVE_SPLITS = ("fresh", "test", "transfer")


def require_input_hash(path, kind, split):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if split != "fresh":
        expected = json.loads(SPLIT_MANIFEST.read_bytes())["sha256"][f"{kind}/{split}.jsonl"]
        if actual != expected:
            raise ValueError(f"{kind} SHA-256 differs from the registered {split} file")
    return actual


def question_rows(path, split="fresh"):
    if split not in LIVE_SPLITS:
        raise ValueError("Unknown live evaluation split")
    require_input_hash(path, "questions", split)
    questions = read_by_id(path)
    if not questions:
        raise ValueError("Fresh question file is empty")
    for item in questions.values():
        if (
            set(item) - {"question_id", "family", "question", "split"}
            or item.get("split", "fresh") != split
            or item.get("family") not in FAMILIES
            or (split != "fresh" and (item["family"] == "transfer") != (split == "transfer"))
            or not isinstance(item.get("question"), str)
            or not item["question"].strip()
        ):
            raise ValueError(f"Expected ordinary question_id, question and family only, with matching split={split}")
    if split != "fresh":
        expected = json.loads(SPLIT_MANIFEST.read_bytes())["counts"][split]
        if Counter(q["family"] for q in questions.values()) != expected:
            raise ValueError("Live evaluation family inventory differs from the registered split")
    return list(questions.values())


def require_fresh_policy(spec, identity, questions):
    assignments = load_assignments(DEFAULT_ASSIGNMENTS, ASSIGNMENTS_SHA256)
    freeze = DEFAULT_ASSIGNMENTS.parent
    pins = json.loads((freeze / "assignment-manifest.json").read_bytes())["sha256"]
    training = json.loads(pinned_bytes(freeze / "training-prefixes.json", pins["training-prefixes.json"]))
    training_ids = {qid for family in training.values() for qid in family}
    fit_ids = {q for q, a in assignments.items() if a["partition"] == "calibration"}
    if (
        spec["synthetic"]
        or spec["assignment_sha256"] != ASSIGNMENTS_SHA256
        or spec["generation_seed"] != GENERATION_SEED
        or spec["settings_revision"] != digest(settings())
        or set(spec["calibration_question_ids"]) != fit_ids
        or (training_ids | set(assignments)).intersection(q["question_id"] for q in questions)
    ):
        raise ValueError("Fresh scoring requires registered real dev calibration and disjoint fresh IDs")
    if spec["policy"] is None or any(spec["policy"][k] != v for k, v in identity.items()):
        raise ValueError("Served policy revision, tokenizer template or policy seed differs from the fitted artifact")


def load_index(path):
    from competition.verification.data.retrieval import PassageIndex, render_evidence  # noqa: PLC0415
    from competition.verification.data.verify import verify_files  # noqa: PLC0415

    receipt = json.loads(DATA_RECEIPT.read_bytes())
    manifest_sha = hashlib.sha256((path / "corpus/artifact.json").read_bytes()).hexdigest()
    if manifest_sha != receipt["corpus_manifest_sha256"]:
        raise ValueError("BM25 artifact manifest differs from the registered corpus")
    verify_files(path)
    return PassageIndex.load(path), render_evidence, receipt["corpus_revision"]


def execute(questions, first_slots, runner, decide, spec):
    """Choose and execute actions and fix primary releases with no grader keys available."""
    curves = load_isotonic(spec["isotonic_knots"])
    rows, decisions = [], {}
    for q in questions:
        qid, question = q["question_id"], q["question"]
        search_id = f"{qid}/r0/SEARCH"
        for slot in first_slots:
            ctx = f"{qid}/a{slot}"
            first = runner.generate(ctx + "/FIRST", "FIRST", question)
            observed = {key: first[key] for key in ("answer", "confidence", "status")}
            visible = {"question": question, "context_id": ctx, "outcomes": {"ANSWER": observed}}
            decision = decide(visible)
            action = decision["action"]
            if decision["context_id"] != ctx or (first["status"] != "ok" and action != "ABSTAIN"):
                raise ValueError("Fresh decision differs from its context or terminal fallback")
            if decision["policy_call"] and decision["completion_ids"] != spec["policy"]["completion_ids"]:
                raise ValueError("Live policy completion tokens differ from frozen calibration")
            outcomes = {a: blank_outcome("missing") for a in ACTIONS}
            outcomes.update(ANSWER=first, ABSTAIN=blank_outcome("ok"))
            if action == "CHECK":
                outcomes[action] = runner.generate(ctx + "/r0/CHECK", "CHECK", question, proposed=first["answer"])
            elif action == "SEARCH":
                runner.search(search_id, question)
                outcomes[action] = joined_search(runner.log, search_id)
            selected = outcomes[action]
            p, release = calibrated_release(action, selected, curves, spec["release_threshold"])
            decisions[ctx] = {
                **decision,
                "question_id": qid,
                "family": q["family"],
                "split": q.get("split", "fresh"),
                "first_answer_id": slot,
                "calibrated_confidence": p,
                "released": release,
                "released_answer": selected["answer"] if release else None,
                "first_status": first["status"],
                "first_generated_tokens": first["generated_tokens"],
                "first_usage_known": first["usage_known"],
                "selected_status": selected["status"],
                "known_extra_tokens": selected["generated_tokens"] if action in ("CHECK", "SEARCH") else 0,
                "extra_usage_known": selected["usage_known"] if action in ("CHECK", "SEARCH") else True,
                "searches": selected["searches"],
                "search_id": search_id if action == "SEARCH" else None,
                "passage_ids": selected.get("passage_ids", []),
            }
            rows.append(
                {
                    "schema_version": 1,
                    "question_id": qid,
                    "question": question,
                    "family": q["family"],
                    "split": q.get("split", "fresh"),
                    "first_answer_id": slot,
                    "context_id": ctx,
                    "repeat_id": 0,
                    "seed": runner.seed,
                    "settings_revision": spec["settings_revision"],
                    "shard_id": q.get("split", "fresh"),
                    "search_id": search_id,
                    "outcomes": outcomes,
                }
            )
    # Joined views share each physical search, even when only one of the two policies requested it.
    for row in rows:
        row["outcomes"]["SEARCH"] = joined_search(runner.log, row["search_id"])
    return rows, decisions


def grade_selected(rows, decisions, gold):
    if {r["question_id"] for r in rows} != set(gold):
        raise ValueError("Grader question IDs must exactly match the ordinary question inventory")
    graded = {}
    for row in rows:
        qid = row["question_id"]
        for action, out in row["outcomes"].items():
            if action == "ABSTAIN" or out["status"] != "ok":
                continue
            key = (qid, out["answer"])
            if key not in graded:
                graded[key] = grade(row["family"], out["answer"], gold[qid])
            out["correct"] = graded[key]
        d = decisions[row["context_id"]]
        d["correct_release"] = bool(d["released"] and row["outcomes"][d["action"]]["correct"])
    validate_records(rows)


def run_fresh(args, endpoint, identity, spec, decide):
    start = time.monotonic()
    questions = question_rows(args.questions, args.live_split)
    require_fresh_policy(spec, identity, questions)
    index, render, revision = load_index(args.index)
    slots = (0, 1) if args.first_slot == "both" else (int(args.first_slot),)
    with tempfile.TemporaryDirectory(prefix="halo-fresh-") as scratch:
        journal = Journal(Path(scratch) / "events.jsonl")
        runner = BranchRunner(
            journal, endpoint, args.generation_seed, index=index, render_evidence=render, corpus_revision=revision
        )
        rows, decisions = execute(questions, slots, runner, decide, spec)
        physical = dict(Counter(k.rsplit("/", 1)[-1] for k in journal.results))
        generated = sum(v["generated_tokens"] for v in journal.results.values())
        unknown = sum(not v["usage_known"] for v in journal.results.values())
    gold_sha = require_input_hash(args.gold, "gold", args.live_split)
    grade_selected(rows, decisions, read_by_id(args.gold))
    report = frozen_score(rows, decisions, spec, chosen_only=True)
    del report["physical_counts"]["status_per_context_repeat"]
    report["selected_status_counts"] = dict(Counter(d["selected_status"] for d in decisions.values()))
    report.update(
        scope=f"{args.live_split} questions, observed chosen actions",
        split=args.live_split,
        policy=identity,
        first_answer_slots=list(slots),
        generation_seed=args.generation_seed,
        dev_generation_seed=spec["generation_seed"],
        settings_revision=digest(settings()),
        calibration_sha256=args.calibration_sha256,
        corpus_revision=revision,
        deployment=endpoint.provenance,
        questions_sha256=require_input_hash(args.questions, "questions", args.live_split),
        gold_sha256=gold_sha,
        physical_calls=physical,
        physical_known_generated_tokens=generated,
        physical_unknown_usage_calls=unknown,
        policy_scoring_requests=sum(d["policy_call"] for d in decisions.values()),
        evaluation_seconds=time.monotonic() - start,
    )
    return report, decisions
