"""Frozen development release curves and policy-specific operating thresholds."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from competition.verification.generation.model import MODEL, REVISION, TEMPLATE_DATE, TEMPLATE_SHA256, digest, settings
from eval.paired import ACTIONS, Costs, common_support, feasible_action, fit_calibration, read_records
from eval.policy import policy_messages

GENERATION_SEED = 20261210
RISK_TARGETS = {"risk_05": 0.05, "risk_10": 0.10, "risk_20": 0.20}
BRANCHES = ACTIONS[:-1]


class SavedIsotonic:
    def __init__(self, knots):
        self.x, self.y = knots

    def predict(self, values):
        return np.interp(values, self.x, self.y)


def load_isotonic(knots):
    if set(knots) != set(BRANCHES):
        raise ValueError("Expected saved isotonic curves for ANSWER, CHECK and SEARCH")
    for action, (xs, ys) in knots.items():
        if (
            not xs
            or len(xs) != len(ys)
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in [*xs, *ys])
            or any(x >= y for x, y in zip(xs, xs[1:], strict=False))
            or any(x > y for x, y in zip(ys, ys[1:], strict=False))
        ):
            raise ValueError(f"Invalid saved isotonic curve for {action}")
    return {a: SavedIsotonic(v) for a, v in knots.items()}


def pinned_bytes(path, expected_sha256):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")
    return data


def load_assignments(path, expected_sha256):
    if expected_sha256 != ASSIGNMENTS_SHA256:
        raise ValueError("Dev assignment SHA-256 differs from the registered assignment")
    entries = [json.loads(line) for line in pinned_bytes(path, expected_sha256).splitlines()]
    assignments = {entry["question_id"]: entry for entry in entries}
    if not assignments or len(assignments) != len(entries):
        raise ValueError("Empty or duplicate dev question assignment")
    groups = {}
    for q, r in assignments.items():
        role, fold = r["partition"], r["tuning_fold"]
        if (
            not isinstance(q, str)
            or not q
            or role not in ("calibration", "selection")
            or (role == "calibration" and (type(fold) is not int or fold not in (0, 1)))
            or (role == "selection" and fold is not None)
        ):
            raise ValueError("Invalid dev question role or tuning fold")
        component = r["component_id"]
        if r["family"] == "multihop" and (not component or groups.setdefault(component, (role, fold)) != (role, fold)):
            raise ValueError("Linked Hotpot component crosses partitions or tuning folds")
    return assignments


def require_cohort(rows, assignments, partition):
    if not rows or any(r["repeat_id"] != 0 for r in rows):
        raise ValueError("Production requires both primary slots (repeat zero) for each question")
    qids = {r["question_id"] for r in rows}
    if (
        len({(r["question_id"], r["first_answer_id"]) for r in rows}) != 2 * len(qids)
        or len(rows) != len(qids) * 2
        or any(r["split"] != ("dev" if partition in ("calibration", "selection") else partition) for r in rows)
    ):
        raise ValueError("Wrong split or incomplete primary context pairs")
    if partition in ("calibration", "selection"):
        expected = {q for q, d in assignments.items() if d["partition"] == partition}
        if qids != expected or any(assignments[r["question_id"]]["family"] != r["family"] for r in rows):
            raise ValueError(f"Dev {partition} rows must match the frozen question IDs and families exactly")
    elif partition not in ("test", "transfer") or qids.intersection(assignments):
        raise ValueError("Held-out rows must be disjoint from all dev questions")
    if any((r["family"] == "transfer") != (partition == "transfer") for r in rows):
        raise ValueError("Transfer family belongs only to the transfer split")


def require_decisions(rows, decisions):
    if set(decisions) != {r["context_id"] for r in rows}:
        raise ValueError("Policy decisions must join exactly to the scored context IDs")
    for row in rows:
        d = decisions[row["context_id"]]
        status = row["outcomes"]["ANSWER"]["status"]
        action = d["action"]
        if d["context_id"] != row["context_id"] or d["status"] != status or d["policy_call"] != (status == "ok"):
            raise ValueError("Decision context or first-answer status mismatch")
        if status == "missing" and action is None:
            continue
        if action not in ACTIONS or feasible_action(row, action) != action:
            raise ValueError("Infeasible recorded policy action")


def risk_thresholds(candidates, n_questions):
    # Include confidence ties atomically. Lower thresholds cover at least as many contexts.
    bins = defaultdict(lambda: [0.0, 0.0])
    for p, correct, weight in candidates:
        bins[p][0] += weight
        bins[p][1] += weight * (not correct)
    result = {
        key: {"target": target, "threshold": None, "oof_coverage": 0.0, "oof_released_error": None}
        for key, target in RISK_TARGETS.items()
    }
    released = wrong = 0.0
    for p, (mass, errors) in sorted(bins.items(), reverse=True):
        released += mass
        wrong += errors
        for value in result.values():
            if wrong / released <= value["target"]:
                value.update(threshold=p, oof_coverage=released / n_questions, oof_released_error=wrong / released)
    return result


def fit_artifact(rows, assignments, assignment_sha256, fit_input_sha256, decisions=None, policy=None):
    require_cohort(rows, assignments, "calibration")
    if (policy is None) != (decisions is None):
        raise ValueError("Tuning thresholds requires policy identity and calibration decisions together")
    if decisions is not None:
        require_decisions(rows, decisions)
    eligible = [r for r in rows if common_support(r)]
    n_questions = len({r["question_id"] for r in eligible})
    counts = Counter(r["question_id"] for r in eligible)
    candidates = []
    fold_receipts = []
    for fold in (0, 1):
        fit = [r for r in rows if assignments[r["question_id"]]["tuning_fold"] != fold]
        held = [r for r in eligible if assignments[r["question_id"]]["tuning_fold"] == fold]
        if not fit or not held:
            raise ValueError("Both registered tuning folds need fitting questions and comparable held contexts")
        models = fit_calibration(fit, BRANCHES)
        if set(models) != set(BRANCHES):
            raise ValueError("An internal dev fold lacks successful examples for a branch")
        fold_receipts.append(
            {
                "held_fold": fold,
                "fit_questions": len({r["question_id"] for r in fit}),
                "held_eligible_questions": len({r["question_id"] for r in held}),
            }
        )
        if decisions is not None:
            for r in held:
                action = decisions[r["context_id"]]["action"]
                selected = r["outcomes"][action]
                if action != "ABSTAIN" and selected["status"] == "ok":
                    p = float(models[action].predict([selected["confidence"]])[0])
                    candidates.append((p, selected["correct"], 1 / counts[r["question_id"]]))
    models = fit_calibration(rows, BRANCHES)
    costs = Costs()
    return {
        "schema": "verification-dev-calibration-v1",
        "partition": "dev_calibration",
        "synthetic": bool(rows[0].get("synthetic", False)),
        "settings_revision": rows[0]["settings_revision"],
        "generation_seed": rows[0]["seed"],
        "policy_prompt_sha256": policy_prompt_hash(),
        "assignment_sha256": assignment_sha256,
        "input_sha256": fit_input_sha256,
        "calibration_question_ids": sorted({r["question_id"] for r in rows}),
        "inner_folds": fold_receipts,
        "lambda": costs.penalty,
        "kappa_T": costs.token,
        "kappa_S": costs.search,
        "release_threshold": costs.threshold,
        "isotonic_knots": {a: [m.X_thresholds_.tolist(), m.y_thresholds_.tolist()] for a, m in models.items()},
        "policy": policy,
        "risk_thresholds": risk_thresholds(candidates, n_questions) if decisions is not None else {},
    }


DEFAULT_ASSIGNMENTS = Path(__file__).resolve().parents[1] / "competition/verification/freeze/dev-assignments.jsonl"
ASSIGNMENTS_SHA256 = "92f3304f003b284eefa6fa09174ab20f38d64d1a404aa0ef29fa625d17009a15"


def load_artifact(path, expected_sha256):
    spec = json.loads(pinned_bytes(path, expected_sha256))
    ids = spec["calibration_question_ids"]
    if (
        spec["schema"] != "verification-dev-calibration-v1"
        or spec["partition"] != "dev_calibration"
        or not isinstance(ids, list)
        or not ids
        or len(ids) != len(set(ids))
        or not all(isinstance(q, str) and q for q in ids)
    ):
        raise ValueError("Invalid development calibration provenance or question IDs")
    costs = Costs(spec["lambda"], spec["kappa_T"], spec["kappa_S"])
    if (
        costs != Costs()
        or spec["release_threshold"] != costs.threshold
        or spec["policy_prompt_sha256"] != policy_prompt_hash()
    ):
        raise ValueError("Frozen primary prices, release threshold or policy prompt differs")
    load_isotonic(spec["isotonic_knots"])
    risks = spec["risk_thresholds"]
    if set(risks) != (set(RISK_TARGETS) if spec["policy"] is not None else set()):
        raise ValueError("Missing or unexpected policy-specific risk targets")
    for name, value in risks.items():
        t = value["threshold"]
        if value["target"] != RISK_TARGETS[name] or (
            t is not None and (type(t) not in (int, float) or not 0 <= t <= 1)
        ):
            raise ValueError("Malformed policy risk threshold")
    return spec


def policy_prompt_hash():
    return digest(policy_messages("", "", 0.0))


def decision_identity(row, model, revision, seed):
    first = row["outcomes"]["ANSWER"]
    return digest(
        [
            model,
            revision,
            seed,
            row["settings_revision"],
            row["context_id"],
            row["question"],
            first["status"],
            first["answer"],
            first["confidence"],
        ]
    )


def read_policy_inputs(decisions_path, score_path, rows, hashes, assignment_sha, *, partition="calibration"):
    data = decisions_path.read_bytes()
    score = json.loads(score_path.read_bytes())
    decision_sha = hashlib.sha256(data).hexdigest()
    if partition not in ("calibration", "selection", "test", "transfer"):
        raise ValueError("Unknown scored partition")
    production = partition != "calibration"
    expected_scope = "production frozen dev calibration" if production else "development calibration decisions"
    if (
        score["scope"] != expected_scope
        or (production and score.get("partition") != partition)
        or (partition in ("test", "transfer") and any(row["split"] != partition for row in rows))
        or score["decisions_sha256"] != decision_sha
        or score["input_sha256"] != hashes
        or score["assignment_sha256"] != assignment_sha
        or score["settings_revision"] != rows[0]["settings_revision"]
        or score["generation_seed"] != rows[0]["seed"]
        or score["policy_prompt_sha256"] != policy_prompt_hash()
    ):
        raise ValueError("Policy decisions, paired input or frozen assignment differ from the collection receipt")
    records = [json.loads(line) for line in data.splitlines()]
    decisions = {r["context_id"]: r for r in records}
    if len(records) != len(decisions):
        raise ValueError("Duplicate context identifier in collected policy decisions")
    if (
        score["frozen_answerer"],
        score["frozen_answerer_revision"],
        score["tokenizer_revision"],
        score["template_date"],
        score["unpinned_date_template_sha256"],
        score["reasoning_effort"],
    ) != (MODEL, REVISION, REVISION, TEMPLATE_DATE, TEMPLATE_SHA256, "low"):
        raise ValueError("Collected decisions use incompatible answerer, tokenizer, template or reasoning settings")
    require_decisions(rows, decisions)
    contexts = {r["context_id"]: r for r in rows}
    for d in records:
        if d["decision_identity"] != decision_identity(
            contexts[d["context_id"]], score["policy"], score["policy_revision"], score["seed"]
        ):
            raise ValueError("Decision prefix or policy identity differs from collection")
        if d["policy_call"]:
            scores = d["log_probability_sums"]
            if (
                set(scores) != set(ACTIONS)
                or any(not math.isfinite(v) or v > 1e-5 for v in scores.values())
                or max(ACTIONS, key=scores.__getitem__) != d["action"]
                or d["completion_ids"] != score["completion_ids"]
            ):
                raise ValueError("Stored policy decision differs from its recorded action scores or completion IDs")
    identity = {
        k: score[k] for k in ("policy", "policy_revision", "seed", "rendered_template_sha256", "completion_ids")
    }
    identity.update(decisions_sha256=decision_sha, score_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest())
    return decisions, identity


def require_registered_generation(rows):
    if (
        not rows
        or rows[0].get("synthetic", False)
        or rows[0]["settings_revision"] != digest(settings())
        or rows[0]["seed"] != GENERATION_SEED
    ):
        raise ValueError("Production requires real paired records with the registered generation seed and settings")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--records",
        required=True,
        type=Path,
        nargs="+",
        help="Only dev calibration partition, both primary slots per question",
    )
    p.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS)
    p.add_argument("--assignments-sha256", default=ASSIGNMENTS_SHA256)
    p.add_argument("--decisions", type=Path, help="Optional policy-specific decisions from --mode dev-decisions")
    p.add_argument("--policy-score", type=Path, help="Collection receipt for --decisions")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if bool(args.decisions) != bool(args.policy_score):
        p.error("Supply --decisions and --policy-score together, or neither for training-label curves")
    assignments = load_assignments(args.assignments, args.assignments_sha256)
    rows, hashes = read_records(args.records)
    require_cohort(rows, assignments, "calibration")
    require_registered_generation(rows)
    decisions, policy = (
        read_policy_inputs(args.decisions, args.policy_score, rows, hashes, args.assignments_sha256)
        if args.decisions
        else (None, None)
    )
    spec = fit_artifact(rows, assignments, args.assignments_sha256, hashes, decisions, policy)
    content = (json.dumps(spec, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as draft:
        try:
            draft.write(content)
            draft.flush()
            os.fsync(draft.fileno())
        except OSError:
            draft.close()
            Path(draft.name).unlink(missing_ok=True)
            raise
    try:
        os.link(draft.name, args.output)
    except FileExistsError:
        if args.output.read_bytes() != content:
            raise ValueError("Destination already contains a different fitted artifact") from None
    finally:
        Path(draft.name).unlink(missing_ok=True)
    sys.stdout.write(json.dumps({"file": str(args.output), "sha256": hashlib.sha256(content).hexdigest()}) + "\n")


if __name__ == "__main__":
    main()
