"""Score the prompted base or served adapter at frozen release thresholds on paired outcomes."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition.verification.generation.model import (
    MODEL,
    REVISION,
    TEMPLATE_DATE,
    TEMPLATE_SHA256,
    Answerer,
    digest,
    settings,
    transport,
)
from eval.calibration import (
    ASSIGNMENTS_SHA256,
    DEFAULT_ASSIGNMENTS,
    GENERATION_SEED,
    decision_identity,
    load_artifact,
    load_assignments,
    policy_prompt_hash,
    require_cohort,
    require_registered_generation,
)
from eval.fresh import LIVE_SPLITS, run_fresh
from eval.paired import (
    ACTIONS,
    Costs,
    calibrated_result,
    calibration_folds,
    common_support,
    feasible_action,
    grouped_folds,
    read_records,
)
from eval.panel_report import entries, interval, question_metrics
from eval.policy import MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS, action_scores, completion_ids, policy_messages
from eval.production import frozen_score, require_deployment, require_held_inventory


def served_policy(cards, requested, deployment):
    matches = [card for card in cards if requested in (card["id"], card.get("root"))]
    if len(matches) != 1:
        raise ValueError(f"Expected one loaded vLLM model or adapter matching {requested!r}")
    card = matches[0]
    if card["id"] == MODEL:
        return card["id"], REVISION
    if card.get("parent") != MODEL:
        raise ValueError("Adapter must be served alongside the frozen BF16 base")
    adapter = deployment.get("adapters", {}).get(card["id"], {})
    if adapter.get("path") != card["root"] or not adapter.get("revision"):
        raise ValueError("Record the loaded adapter path and immutable revision in deployment.adapters[served_name]")
    return card["id"], adapter["revision"]


def decision_rows(rows, tokenizer, url, model, seed, send=transport, *, measure_latency=False):
    decisions = {}
    for row in rows:
        context = row["context_id"]
        if context in decisions:
            continue
        first = row["outcomes"]["ANSWER"]
        disposition = feasible_action(row, "ANSWER")
        if disposition != "ANSWER":
            decisions[context] = {
                "context_id": context,
                "status": first["status"],
                "action": disposition,
                "policy_call": False,
            }
            if measure_latency:
                decisions[context]["policy_latency_ms"] = 0.0
            continue
        prompt = policy_messages(row["question"], first["answer"], first["confidence"])
        prefix, suffixes = completion_ids(tokenizer, prompt)
        started = time.perf_counter()
        scores = action_scores(send, url, model, seed, prefix, suffixes)
        elapsed_ms = (time.perf_counter() - started) * 1000
        decisions[context] = {
            "context_id": context,
            "status": "ok",
            "policy_call": True,
            "prompt_tokens": len(prefix),
            "prompt_ids_sha256": digest(prefix),
            "completion_ids": suffixes,
            "log_probability_sums": scores,
            "action": max(ACTIONS, key=scores.__getitem__),
        }
        if measure_latency:
            decisions[context]["policy_latency_ms"] = elapsed_ms
    return decisions


def held_out_score(rows, choices, seed):
    costs = Costs()
    folds = grouped_folds(rows, seed)
    observations = []
    eligible = [r for r in rows if common_support(r)]
    unavailable = Counter(
        "first_answer_pending"
        if r["outcomes"]["ANSWER"]["status"] == "missing"
        else "four_action_outcome_pending_or_unknown_cost"
        for r in rows
        if not common_support(r)
    )
    for _, _, held, calibrators, pending in calibration_folds(rows, eligible, folds, ACTIONS):
        if pending:
            return {
                "pending": pending,
                "scored_questions": 0,
                "scored_context_repeats": 0,
                "unavailable": dict(unavailable),
                "metrics_on_available": {},
            }
        for row in held:
            action = feasible_action(row, choices[row["context_id"]]["action"])
            result = calibrated_result(row, action, calibrators, costs)
            observations.append(
                (
                    row["question_id"],
                    row["family"],
                    row["context_id"],
                    row["repeat_id"],
                    entries(row, {action: result}, action),
                )
            )
    n_questions = len({x[0] for x in observations})
    metrics = {}
    if n_questions:
        indices = np.random.default_rng(seed).integers(n_questions, size=(1000, n_questions))
        metrics = {k: interval(v) for k, v in question_metrics(observations, indices).items()}
    return {
        "support": "Resolved four-action comparison with one question weight shared among its eligible context repeats",
        "scored_questions": n_questions,
        "scored_context_repeats": len(observations),
        "unavailable": dict(unavailable),
        "metrics_on_available": metrics,
    }


def connect_policy(deployment, model, seed, *, offline_hub_cache=None):
    roots = (offline_hub_cache.resolve(strict=True), offline_hub_cache.absolute()) if offline_hub_cache else None
    endpoint = Answerer(os.environ["VLLM_SERVER_URL"], deployment, local_cache_roots=roots)
    requested, revision = served_policy(transport(endpoint.url + "/v1/models")["data"], model, deployment)
    rendered_sha = hashlib.sha256(endpoint.tokenizer.chat_template.encode()).hexdigest()
    identity = {
        "policy": requested,
        "policy_revision": revision,
        "seed": seed,
        "rendered_template_sha256": rendered_sha,
    }
    return endpoint, identity


def write_score(args, result, decisions):
    if args.decisions:
        args.decisions.parent.mkdir(parents=True, exist_ok=True)
        args.decisions.write_text(
            "".join(json.dumps(d, allow_nan=False) + "\n" for d in decisions.values()), encoding="utf-8"
        )
        result["decisions_sha256"] = hashlib.sha256(args.decisions.read_bytes()).hexdigest()
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("production", "dev-decisions", "panel-diagnostic", "fresh"),
        default=os.getenv("VERIFICATION_MODE", "production"),
    )
    parser.add_argument(
        "--partition",
        choices=("selection", "test", "transfer"),
        default=os.getenv("VERIFICATION_PARTITION", "selection"),
    )
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--assignments-sha256", default=ASSIGNMENTS_SHA256)
    parser.add_argument("--calibration", type=Path, default=os.getenv("VERIFICATION_CALIBRATION"))
    parser.add_argument("--calibration-sha256", default=os.getenv("VERIFICATION_CALIBRATION_SHA256"))
    parser.add_argument(
        "--cohort",
        type=Path,
        default=os.getenv("VERIFICATION_COHORT"),
        help="Pinned held-out questions JSONL for test or transfer",
    )
    parser.add_argument("--cohort-sha256", default=os.getenv("VERIFICATION_COHORT_SHA256"))
    parser.add_argument("--model", required=True, help="Served base or adapter Hub ID, path, or vLLM adapter name")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--records",
        type=Path,
        default=os.getenv("VERIFICATION_RECORDS"),
        help="Private paired outcomes for one cohort",
    )
    parser.add_argument(
        "--deployment",
        type=Path,
        default=os.getenv("VERIFICATION_DEPLOYMENT"),
        help="Provider launch metadata. Defaults to the unique deployment-*.json beside the shard.",
    )
    parser.add_argument(
        "--decisions", type=Path, help="Private JSONL path for per-context scores and token boundaries"
    )
    parser.add_argument("--output", type=Path, help="Compact policy score report (default stdout)")
    parser.add_argument("--questions", type=Path, help="Ordinary question JSONL for live scoring")
    parser.add_argument("--live-split", choices=LIVE_SPLITS, default="fresh")
    parser.add_argument("--gold", type=Path, help="Separate fresh grader keys; opened after decisions and release")
    parser.add_argument("--index", type=Path, help="Local versioned corpus and BM25 index directory")
    parser.add_argument(
        "--offline-hub-cache",
        type=Path,
        help="Verify a loopback server's resolved snapshot against this mounted Hub cache",
    )
    parser.add_argument("--first-slot", choices=("0", "1", "both"), default="0")
    parser.add_argument("--generation-seed", type=int, default=GENERATION_SEED, help="Fresh answerer sampling seed")
    args = parser.parse_args()
    if args.live_split != "fresh" and args.mode != "fresh":
        parser.error("--live-split applies only to live --mode fresh execution")
    if args.mode == "fresh":
        if not all(
            (args.questions, args.gold, args.index, args.deployment, args.calibration, args.calibration_sha256)
        ):
            parser.error(
                "Fresh mode requires --questions, --gold, --index, --deployment, --calibration and its SHA-256"
            )
        if args.records or args.questions.resolve() == args.gold.resolve():
            parser.error("Fresh mode requires separate ordinary questions and grader keys; omit paired records")
    if not args.records and args.mode != "fresh":
        parser.error("Set VERIFICATION_RECORDS or pass --records with a frozen paired cohort")
    if not args.deployment:
        deployments = list(args.records.parent.glob("deployment-*.json"))
        if len(deployments) != 1:
            parser.error("Supply --deployment with the serving launch metadata")
        args.deployment = deployments[0]
    inputs = {
        p.resolve()
        for p in (
            args.records,
            args.deployment,
            args.assignments,
            args.cohort,
            args.calibration,
            args.questions,
            args.gold,
        )
        if p
    }
    outputs = [p.resolve() for p in (args.output, args.decisions) if p]
    if len(outputs) != len(set(outputs)) or inputs.intersection(outputs):
        parser.error("Reports and decisions need different destinations, separate from the frozen inputs")
    if args.mode == "fresh":
        spec = load_artifact(args.calibration, args.calibration_sha256)
        deployment = json.loads(args.deployment.read_bytes())
        endpoint, identity = connect_policy(
            deployment, args.model, args.seed, offline_hub_cache=args.offline_hub_cache
        )

        def decide(visible):
            return decision_rows(
                [visible],
                endpoint.tokenizer,
                endpoint.url,
                identity["policy"],
                args.seed,
                send=transport,
                measure_latency=True,
            )[visible["context_id"]]

        report, decisions = run_fresh(args, endpoint, identity, spec, decide)
        write_score(args, report, decisions)
        return
    rows, hashes = read_records([args.records])
    spec = None
    if args.mode == "panel-diagnostic":
        if (
            not rows
            or rows[0].get("synthetic", False)
            or rows[0]["settings_revision"] != digest(settings())
            or any(r["split"] != "panel" for r in rows)
            or rows[0]["seed"] != args.seed
        ):
            parser.error("Panel diagnostic requires only panel rows from the requested generation seed")
    else:
        require_registered_generation(rows)
        assignments = load_assignments(args.assignments, args.assignments_sha256)
        partition = "calibration" if args.mode == "dev-decisions" else args.partition
        require_cohort(rows, assignments, partition)
        if args.mode == "production":
            if not args.calibration or not args.calibration_sha256:
                parser.error("Production requires the frozen --calibration file and its --calibration-sha256")
            spec = load_artifact(args.calibration, args.calibration_sha256)
            if args.partition in ("test", "transfer"):
                if not args.cohort or not args.cohort_sha256:
                    parser.error("Supply the pinned held-out --cohort JSONL and --cohort-sha256")
                require_held_inventory(rows, args.cohort, args.cohort_sha256, partition)
        elif not args.decisions or not args.output:
            parser.error("Collecting dev decisions requires --decisions and a collection receipt via --output")
    deployment = json.loads(args.deployment.read_bytes())
    endpoint, identity = connect_policy(deployment, args.model, args.seed, offline_hub_cache=args.offline_hub_cache)
    requested, revision = identity["policy"], identity["policy_revision"]
    if spec is not None:
        require_deployment(rows, assignments, args.assignments_sha256, args.partition, spec, identity)
    decisions = decision_rows(
        rows,
        endpoint.tokenizer,
        endpoint.url,
        requested,
        args.seed,
        send=transport,
        measure_latency=(args.mode == "production"),
    )
    if args.mode in ("dev-decisions", "production"):
        for row in rows:
            decisions[row["context_id"]]["decision_identity"] = decision_identity(row, requested, revision, args.seed)
    result = {
        "scope": "development calibration decisions"
        if args.mode == "dev-decisions"
        else "paired panel, provisional two-fold calibration",
        "settings_revision": rows[0]["settings_revision"],
        "generation_seed": rows[0]["seed"],
        "policy_prompt_sha256": policy_prompt_hash(),
        "policy": requested,
        "policy_revision": revision,
        "frozen_answerer": MODEL,
        "frozen_answerer_revision": REVISION,
        "tokenizer_revision": REVISION,
        "unpinned_date_template_sha256": TEMPLATE_SHA256,
        "rendered_template_sha256": identity["rendered_template_sha256"],
        "template_date": TEMPLATE_DATE,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "reasoning_effort": "low",
        "seed": args.seed,
        "deployment": endpoint.provenance,
        "boundary": "End of add_generation_prompt=False prompt. Sum all subsequent assistant completion tokens through <|return|>, with empty thinking.",
        "input_sha256": hashes,
        "contexts": len(decisions),
        "model_scored_contexts": sum(d["policy_call"] for d in decisions.values()),
        "fallback_abstentions": sum(not d["policy_call"] and d["action"] == "ABSTAIN" for d in decisions.values()),
        "action_counts": dict(Counter(r["action"] for r in decisions.values() if r["action"] is not None)),
        "completion_ids": next((d["completion_ids"] for d in decisions.values() if d["status"] == "ok"), None),
    }
    if args.mode == "panel-diagnostic":
        result.update(held_out_score(rows, decisions, args.seed))
    else:
        result.update(assignment_sha256=args.assignments_sha256, partition=partition)
        if spec is not None:
            result.update(
                frozen_score(rows, decisions, spec),
                calibration_sha256=args.calibration_sha256,
                cohort_sha256=args.cohort_sha256 if partition in ("test", "transfer") else None,
            )
    write_score(args, result, decisions)


if __name__ == "__main__":
    main()
