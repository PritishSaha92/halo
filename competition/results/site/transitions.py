"""Rebuild the exploratory counts from the original live evaluation logs.

python competition/results/site/transitions.py RUN_ROOT > transitions.csv
RUN_ROOT contains test-<seed>/<policy>/decisions.jsonl for each scored run.
Only grouped counts leave this script. The site builds from the included CSV.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HEADER = ("generation_seed", "family", "base_action", "adapter_action", "base_outcome", "adapter_outcome", "count")
POLICIES = ("base", "mean_center-final")


def classify(row):
    if not row["policy_call"]:
        if row["released"] or row["action"] != "ABSTAIN":
            raise ValueError("Invalid forced abstention")
        return "forced", "forced"
    action = row["action"]
    if row["released"]:
        if action == "ABSTAIN" or row["calibrated_confidence"] < 0.75:
            raise ValueError("Unexpected release")
        return action, "correct" if row["correct_release"] else "wrong"
    if action == "ABSTAIN":
        return action, "explicit"
    if row["selected_status"] != "ok":
        return action, "failed"
    if not row["calibrated_confidence"] < 0.75:
        raise ValueError("Unexplained withholding")
    return action, "threshold"


def aggregate(root, report):
    counts = Counter()
    for seed, runs in report["runs"].items():
        pair = []
        for policy in POLICIES:
            raw = (root / f"test-{seed}" / policy / "decisions.jsonl").read_bytes()
            if hashlib.sha256(raw).hexdigest() != runs[policy]["decisions_sha256"]:
                raise ValueError(f"Different decision file for {seed}/{policy}")
            rows = [json.loads(line) for line in raw.splitlines()]
            keyed = {x["context_id"]: x for x in rows}
            if len(keyed) != len(rows) or len(rows) != 1500:
                raise ValueError("Missing or duplicate live attempts")
            pair.append(keyed)
        base, trained = pair
        if base.keys() != trained.keys():
            raise ValueError("Different questions")
        for key, a in base.items():
            b = trained[key]
            if a["family"] != b["family"] or a["policy_call"] != b["policy_call"]:
                raise ValueError("Eligibility or family mismatch")
            if a["policy_call"] and a["prompt_ids_sha256"] != b["prompt_ids_sha256"]:
                raise ValueError("Decision prompt mismatch")
            left, x = classify(a)
            right, y = classify(b)
            counts[seed, a["family"], left, right, x, y] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    live = json.loads(Path(__file__).resolve().parents[1].joinpath("live-test.json").read_bytes())
    totals = aggregate(args.root, live)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for group, n in sorted(totals.items()):
        writer.writerow((*group, n))
