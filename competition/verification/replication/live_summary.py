"""Check all live receipts and independently reconstruct the two submitted means."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from competition.verification.generation.model import IMAGE, MODEL
from competition.verification.generation.runner import read_by_id
from competition.verification.smoke.serve import file_hash as file_sha

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def decision_totals(rows, questions, costs, release):
    if len(rows) != len(questions) or {r["question_id"] for r in rows} != set(questions):
        raise ValueError("Incomplete or duplicate question inventory")
    totals = Counter()
    for row in rows:
        qid = row["question_id"]
        action = row["action"]
        if (
            row["context_id"] != qid + "/a0"
            or row["first_answer_id"] != 0
            or row["family"] != questions[qid]["family"]
            or row["split"] != questions[qid]["split"]
            or action not in ("ANSWER", "CHECK", "SEARCH", "ABSTAIN")
            or (row["first_status"] != "ok" and action != "ABSTAIN")
            or not row["first_usage_known"]
            or not row["extra_usage_known"]
            or type(row["known_extra_tokens"]) is not int
            or row["known_extra_tokens"] < 0
            or row["searches"] not in (0, 1)
            or (action != "SEARCH" and row["searches"])
            or (action in ("ANSWER", "ABSTAIN") and row["known_extra_tokens"])
        ):
            raise ValueError("Invalid action, slot or cost")
        confidence = row["calibrated_confidence"]
        candidate = action != "ABSTAIN" and row["selected_status"] == "ok"
        if candidate != (confidence is not None) or (candidate and not 0 <= confidence <= 1):
            raise ValueError("Unusable calibrated confidence")
        delivered = (
            action != "ABSTAIN" and row["selected_status"] == "ok" and confidence is not None and confidence >= release
        )
        if (
            row["released"] is not delivered
            or type(row["correct_release"]) is not bool
            or (row["correct_release"] and not delivered)
        ):
            raise ValueError("Release decision does not follow the frozen rule")
        totals["correct"] += row["correct_release"]
        totals["wrong"] += delivered and not row["correct_release"]
        totals["extra_tokens"] += row["known_extra_tokens"]
        totals["lookups"] += row["searches"]
        totals[action] += 1
    n = len(rows)
    delivered = totals["correct"] + totals["wrong"]
    utility = (
        totals["correct"]
        - costs["lambda"] * totals["wrong"]
        - costs["kappa_T"] * totals["extra_tokens"] / 1000
        - costs["kappa_S"] * totals["lookups"]
    ) / n
    return {
        **totals,
        "questions": n,
        "utility": utility,
        "coverage": delivered / n,
        "released_error": totals["wrong"] / delivered if delivered else None,
    }


def verify_run(directory, questions, plan, policy, seed, qhash, gold_hash, split):
    receipt = load(directory / "receipt.json")
    score = load(directory / "score.json")
    base = policy == "base"
    expected = {
        "policy": MODEL if base else policy,
        "policy_revision": plan["model_tokenizer_revision" if base else "weights_sha256"],
        "seed": 0,
        "rendered_template_sha256": load(HERE / "selection-lock.json")["template_sha256"],
    }
    cal = plan["base_calibration_sha256" if base else "policy_calibration_sha256"]
    decisions = directory / "decisions.jsonl"
    if (
        receipt["mode"] != f"{split} evaluation"
        or receipt["deployment"]["image"] != IMAGE
        or "B200" not in receipt["gpu"]
        or score["deployment"]["image"] != IMAGE
        or score["deployment"]["launch_line"] != receipt["deployment"]["launch_line"]
        or receipt["score_sha256"] != file_sha(directory / "score.json")
        or receipt["decisions_sha256"] != file_sha(decisions)
        or receipt["decisions_sha256"] != score["decisions_sha256"]
        or receipt["adapter_config_sha256"] != (None if base else plan["adapter_config_sha256"])
        or receipt["first_slot"] != "0"
        or receipt["questions"] != len(questions)
        or not 0 < receipt["total_seconds"] < plan["live"]["cutoff_seconds"]
        or any(
            item["policy"] != expected
            or item["calibration_sha256"] != cal
            or item["questions_sha256"] != qhash
            or item["generation_seed"] != seed
            or item["split"] != split
            for item in (score, receipt)
        )
        or score["gold_sha256"] != gold_hash
        or score["settings_revision"] != plan["settings"]
        or score["first_answer_slots"] != [0]
        or score["corpus_revision"] != plan["corpus"]
        or score["physical_unknown_usage_calls"]
        or score["unavailable"]
        or score["operating_thresholds"]["primary"] != plan["release"]
        or score["primary_costs"] != plan["primary_costs"]
    ):
        raise ValueError(f"Invalid evidence for {policy} at {seed}")
    rows = [json.loads(line) for line in decisions.read_bytes().splitlines()]
    values = decision_totals(rows, questions, plan["primary_costs"], plan["release"])
    if score["physical_calls"]["FIRST"] != len(questions) or score["physical_known_generated_tokens"] != values[
        "extra_tokens"
    ] + sum(r["first_generated_tokens"] for r in rows):
        raise ValueError("Physical usage differs from decision records")
    primary = score["pooled"]["policies"]["primary"]
    for name in ("utility", "coverage", "released_error"):
        actual = primary[name]["estimate"]
        if actual != values[name] and (
            actual is None or values[name] is None or not math.isclose(actual, values[name], abs_tol=1e-10)
        ):
            raise ValueError(f"Independent calculation differs for {name}")
    return {
        **values,
        "gpu": receipt["gpu"],
        "seconds": receipt["total_seconds"],
        "receipt_sha256": file_sha(directory / "receipt.json"),
        "score_sha256": receipt["score_sha256"],
        "decisions_sha256": receipt["decisions_sha256"],
    }


def combine(root, question_path, keys, split):
    plan = load(HERE / "saturday-protocol.json")
    manifest = load(HERE.parent / "data/split-manifest.json")
    live = plan["live"]
    qhash, gold_hash = file_sha(question_path), file_sha(keys)
    questions = read_by_id(question_path)
    if split == "test":
        if qhash != manifest["sha256"]["questions/test.jsonl"] or gold_hash != manifest["sha256"]["gold/test.jsonl"]:
            raise ValueError("Test inputs do not match the registered inventory")
        seeds, n = live["generation_seeds"], live["questions"]
    elif split == "fresh":
        hashes = load(HERE / "fresh-maths-audit.json")["sha256"]
        if qhash != hashes["questions.jsonl"] or gold_hash != hashes["gold.jsonl"]:
            raise ValueError("Unexpected fresh maths inputs")
        seeds, n = [plan["fresh_maths"]["generation_seed"]], plan["fresh_maths"]["items"]
    else:
        raise ValueError("Unknown live split")
    if len(questions) != n or any(q["split"] != split for q in questions.values()):
        raise ValueError("Wrong cohort")
    runs = {}
    for seed in seeds:
        runs[seed] = {
            policy: verify_run(root / str(seed) / policy, questions, plan, policy, seed, qhash, gold_hash, split)
            for policy in live["policies"]
        }
    baseline, value = (fmean(r[p]["utility"] for r in runs.values()) for p in live["policies"])
    return {
        "split": split,
        "questions_sha256": qhash,
        "gold_sha256": gold_hash,
        "runs": runs,
        "base_mean": baseline,
        "adapter_mean": value,
        "difference": value - baseline,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "fresh"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = combine(args.root, args.questions, args.gold, args.split)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
