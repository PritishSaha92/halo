"""Paired intervention outcomes and the confidence release rule."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from sklearn.isotonic import IsotonicRegression

if __package__:
    from .policy import ACTIONS, PRIMARY_PENALTY, PRIMARY_SEARCH_PRICE, PRIMARY_TOKEN_PRICE
else:
    from policy import ACTIONS, PRIMARY_PENALTY, PRIMARY_SEARCH_PRICE, PRIMARY_TOKEN_PRICE

STATUSES = ("ok", "missing", "parse_error", "timeout", "truncated", "error")
FAMILIES = ("factual", "multihop", "maths", "transfer")


def read_records(paths):
    rows = []
    hashes = {}
    for path in map(Path, paths):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path.name}:{number}: malformed JSON record") from exc
        if path.name not in hashes:
            hashes[path.name] = digest.hexdigest()
        else:
            hashes[str(path)] = digest.hexdigest()
    validate_records(rows)
    return sorted(rows, key=lambda row: (row["context_id"], row["repeat_id"])), hashes


def validate_records(rows):
    """Reject duplicate contexts, inconsistent joins and malformed branch data."""
    seen = set()
    shared = {}
    questions = {}
    for row in rows:
        qid, ctx, repeat = row["question_id"], row["context_id"], row["repeat_id"]
        if (
            row["schema_version"] != 1
            or row["family"] not in FAMILIES
            or not qid
            or type(repeat) is not int
            or repeat < 0
            or row["first_answer_id"] not in (0, 1)
            or ctx != f"{qid}/a{row['first_answer_id']}"
            or row["search_id"] != f"{qid}/r{repeat}/SEARCH"
        ):
            raise ValueError(f"Invalid v1 identifiers for {ctx}, repeat {repeat}")
        if (ctx, repeat) in seen:
            raise ValueError(f"Duplicate {ctx}, repeat {repeat}")
        seen.add((ctx, repeat))
        question = row["question"], row["family"], row["split"]
        if questions.setdefault(qid, question) != question:
            raise ValueError(f"Inconsistent question record {qid}")
        if set(row["outcomes"]) != set(ACTIONS):
            raise ValueError(f"{ctx} requires four outcomes (use status='missing' for pending branches)")
        for action, result in row["outcomes"].items():
            status = result["status"]
            if status not in STATUSES:
                raise ValueError(f"Unknown {action} status {status!r}")
            if status != "ok" and result["correct"] is not None:
                raise ValueError(f"Unsuccessful {action} has a grade in {ctx}")
            if status == "ok" and action != "ABSTAIN":
                p = result["confidence"]
                if (
                    type(p) not in (int, float)
                    or not 0 <= p <= 1
                    or not result["answer"]
                    or type(result["correct"]) is not bool
                ):
                    raise ValueError(f"Invalid completed {action} in {ctx}")
            if (
                type(result["generated_tokens"]) is not int
                or result["generated_tokens"] < 0
                or type(result["searches"]) is not int
                or result["searches"] not in (0, 1)
                or (action != "SEARCH" and result["searches"] > 0)
                or not math.isfinite(result["latency_ms"])
                or result["latency_ms"] < 0
            ):
                raise ValueError(f"Invalid {action} cost for {ctx}")
            if action == "ABSTAIN" and (status != "ok" or result["generated_tokens"] or result["answer"] is not None):
                raise ValueError(f"ABSTAIN must withhold without generating in {ctx}")
            if action in ("ANSWER", "SEARCH"):
                key = (action, ctx if action == "ANSWER" else row["search_id"])
                if shared.setdefault(key, result) != result:
                    raise ValueError(f"Inconsistent shared {key}")
    if len({row["settings_revision"] for row in rows}) > 1 or len({row["seed"] for row in rows}) > 1:
        raise ValueError("Compare one settings revision and one generation seed at a time")
    if len({row.get("synthetic", False) for row in rows}) > 1:
        raise ValueError("Real outcomes and synthetic fixtures must be analyzed separately")


def counts(rows):
    physical = {}
    states = defaultdict(Counter)
    for row in rows:
        for action, outcome in row["outcomes"].items():
            states[action][outcome["status"]] += 1
            if action == "ABSTAIN":
                continue
            key = (
                row["search_id"]
                if action == "SEARCH"
                else row["context_id"]
                if action == "ANSWER"
                else (row["context_id"], row["repeat_id"])
            )
            physical[action, key] = outcome
    physical_cost = {}
    for action in ACTIONS[:-1]:
        outcomes = [v for (a, _), v in physical.items() if a == action and v.get("attempted", True)]
        physical_cost[action] = {
            "distinct_outcomes": sum(o["status"] != "missing" for o in outcomes),
            "known_generated_tokens": sum(o["generated_tokens"] for o in outcomes),
            "unknown_usage": sum(not o.get("usage_known", True) for o in outcomes),
            "searches": sum(o["searches"] for o in outcomes),
            "latency_ms": sum(o["latency_ms"] for o in outcomes),
        }
    return {
        "questions": len({r["question_id"] for r in rows}),
        "contexts": len({r["context_id"] for r in rows}),
        "context_repeats": len(rows),
        "status_per_context_repeat": dict(states),
        "physical_cost": physical_cost,
    }


def grouped_folds(rows, seed):
    families = defaultdict(set)
    for row in rows:
        families[row["family"]].add(row["question_id"])
    folds = {}
    for family in sorted(families):
        ordered = sorted(families[family], key=lambda q: hashlib.sha256(f"{seed}/{q}".encode()).digest())
        offset = len(folds)
        folds.update((qid, (offset + pos) % 2) for pos, qid in enumerate(ordered))
    return folds


def feasible_action(row, requested):
    """Pending first answers have no decision yet. A terminal failure can only abstain."""
    if requested not in ACTIONS:
        raise ValueError(f"Unknown policy action {requested!r}")
    status = row["outcomes"]["ANSWER"]["status"]
    if status == "missing":
        return None
    return requested if status == "ok" else "ABSTAIN"


def common_support(row, actions=ACTIONS):
    """All requested policies can be compared on this row with known incremental costs."""
    for requested in actions:
        action = feasible_action(row, requested)
        if action is None:
            return False
        outcome = row["outcomes"][action]
        if outcome["status"] == "missing" or (action in ("CHECK", "SEARCH") and not outcome.get("usage_known", True)):
            return False
    return True


def fit_calibration(rows, actions):
    """Weight each question equally within a branch, across valid distinct physical observations."""
    calibrators = {}
    for action in actions:
        if action == "ABSTAIN":
            continue
        samples = {}
        for row in rows:
            outcome = row["outcomes"][action]
            if feasible_action(row, action) != action or outcome["status"] != "ok":
                continue
            key = (
                row["search_id"]
                if action == "SEARCH"
                else (row["context_id"], row["repeat_id"] if action == "CHECK" else 0)
            )
            samples[key] = (row["question_id"], outcome["confidence"], outcome["correct"])
        if samples:
            freq = Counter(qid for qid, _, _ in samples.values())
            calibrators[action] = IsotonicRegression(out_of_bounds="clip").fit(
                [p for _, p, _ in samples.values()],
                [correct for _, _, correct in samples.values()],
                sample_weight=[1 / freq[qid] for qid, _, _ in samples.values()],
            )
    return calibrators


def calibration_folds(rows, eligible, folds, actions):
    """Yield comparable fitting and held cohorts. An unmeasurable fold makes the comparison pending."""
    for fold in (0, 1):
        fit = [r for r in eligible if folds[r["question_id"]] != fold]
        held = [r for r in eligible if folds[r["question_id"]] == fold]
        if not fit or not held:
            yield fold, fit, held, {}, "Need eligible questions in both folds"
            return
        # Incomplete searches still leave valid first answers for learning the release rule.
        calibrators = fit_calibration([r for r in rows if folds[r["question_id"]] != fold], actions)
        missing = [
            a
            for a in actions
            if a != "ABSTAIN"
            and a not in calibrators
            and any(feasible_action(r, a) == a and r["outcomes"][a]["status"] == "ok" for r in held)
        ]
        if missing:
            yield fold, fit, held, calibrators, f"Fitting fold {1 - fold} lacks a graded observation for {missing}"
            return
        yield fold, fit, held, calibrators, None


@dataclass(frozen=True)
class Costs:
    penalty: float = PRIMARY_PENALTY
    token: float = PRIMARY_TOKEN_PRICE
    search: float = PRIMARY_SEARCH_PRICE

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in (self.penalty, self.token, self.search)):
            raise ValueError("Utility coefficients must be finite and nonnegative")

    @property
    def threshold(self):
        return self.penalty / (1 + self.penalty)


def calibrated_release(action, result, calibrators, threshold):
    confidence = None
    if action != "ABSTAIN" and result["status"] == "ok":
        if action not in calibrators:
            raise ValueError(f"No successful {action} observations for fitting calibration")
        confidence = float(calibrators[action].predict([result["confidence"]])[0])
    released = confidence is not None and confidence >= threshold
    return confidence, released


def calibrated_result(row, action, calibrators, costs, *, threshold=None):
    action = feasible_action(row, action)
    if action is None or not common_support(row, (action,)):
        raise ValueError("Pending decisions or unknown intervention costs have no measured utility")
    result = row["outcomes"][action]
    confidence, released = calibrated_release(
        action, result, calibrators, costs.threshold if threshold is None else threshold
    )
    correct = bool(result["correct"]) and released
    extra = result["generated_tokens"] if action in ("CHECK", "SEARCH") else 0
    utility = (
        correct
        - costs.penalty * (released and not correct)
        - costs.token * extra / 1000
        - costs.search * result["searches"]
    )
    return {
        "action": action,
        "utility": utility,
        "p": confidence,
        "released": released,
        "correct_release": correct,
        "extra_tokens": extra,
        "searches": result["searches"],
        "extra_latency_ms": result["latency_ms"] if action in ("CHECK", "SEARCH") else 0,
    }
