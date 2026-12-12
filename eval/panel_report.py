"""Question-grouped, two-fold calibration and policy comparisons on the verification panel."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .paired import (
        ACTIONS,
        Costs,
        calibrated_result,
        calibration_folds,
        common_support,
        counts,
        feasible_action,
        grouped_folds,
        read_records,
    )
else:
    from paired import (
        ACTIONS,
        Costs,
        calibrated_result,
        calibration_folds,
        common_support,
        counts,
        feasible_action,
        grouped_folds,
        read_records,
    )


def scored(rows, actions, calibrators, costs):
    return [(row, {a: calibrated_result(row, a, calibrators, costs) for a in actions}) for row in rows]


def fit_router(training, actions):
    """Maximize fitting-fold utility for abstain / intervention / answer bands."""
    sizes = Counter(row["question_id"] for row, _ in training)
    bands = defaultdict(Counter)
    for row, outcomes in training:
        p = outcomes["ANSWER"]["p"]
        if p is not None:
            for action in actions:
                bands[p][action] += outcomes[action]["utility"] / sizes[row["question_id"]]
    values = sorted(bands)
    # Candidate cuts are before each distinct observed confidence and above the entire interval.
    thresholds = [*values, 2.0]
    best = None
    for middle in [a for a in ("CHECK", "SEARCH", "ABSTAIN") if a in actions]:
        prefix = np.array([0.0, *np.cumsum([bands[p][middle] for p in values])])
        answers = np.array([0.0, *np.cumsum([bands[p]["ANSWER"] for p in values])])
        start = 0
        for end in range(len(thresholds)):
            if prefix[end] < prefix[start]:
                start = end
            utility = float(prefix[end] - prefix[start] + answers[-1] - answers[end])
            if best is None or utility > best[0]:
                best = utility, {"low": thresholds[start], "high": thresholds[end], "middle": middle}
    return best[1]


def route(router, confidence):
    if confidence is None or confidence < router["low"]:
        return "ABSTAIN"
    return router["middle"] if confidence < router["high"] else "ANSWER"


def fit_and_choose(training, held, actions, seed):
    router = fit_router(training, actions)
    groups = defaultdict(list)
    for pair in training:
        groups[pair[0]["family"]].append(pair)
    family_routers = {family: fit_router(group, actions) for family, group in groups.items()}
    decisions = {f"always_{a.lower()}": [a] * len(held) for a in actions}
    decisions["oracle"] = [max(actions, key=lambda a, results=out: results[a]["utility"]) for _, out in held]
    decisions["confidence"] = [route(router, out["ANSWER"]["p"]) for _, out in held]
    family = [route(family_routers.get(row["family"], router), out["ANSWER"]["p"]) for row, out in held]
    decisions["confidence_plus_family"] = family
    shuffled = family.copy()
    rng = random.Random(seed)
    question_sizes = Counter(row["question_id"] for row, _ in held)
    strata = defaultdict(list)
    for index, (row, _) in enumerate(held):
        if row["outcomes"]["ANSWER"]["status"] == "ok":
            strata[row["family"], question_sizes[row["question_id"]]].append(index)
    # A permuted action keeps its question weight even when only some questions have repeats.
    for positions in strata.values():
        choices = [family[i] for i in positions]
        rng.shuffle(choices)
        for i, action in zip(positions, choices, strict=True):
            shuffled[i] = action
    decisions["random_matched_family_router"] = shuffled
    for name, choices in decisions.items():
        decisions[name] = [feasible_action(row, a) for (row, _), a in zip(held, choices, strict=True)]
    unseen = sorted({row["family"] for row, _ in held} - family_routers.keys())
    return decisions, {"pooled": router, "family": family_routers, "pooled_fallback_families": unseen}


def entries(row, outcomes, action):
    result = outcomes[action]
    action = result["action"]
    first = row["outcomes"]["ANSWER"]
    selected = row["outcomes"][action]
    pair = action in ("CHECK", "SEARCH") and first["status"] == "ok"
    return {
        "utility": result["utility"],
        "correct_delivery": float(result["correct_release"]),
        "coverage": float(result["released"]),
        "wrong_release": float(result["released"] and not result["correct_release"]),
        "first_forced_accuracy": float(first["correct"] is True),
        "selected_correct": float(selected["correct"] is True),
        "selected": float(action != "ABSTAIN"),
        "rescue": float(pair and not first["correct"] and selected["correct"] is True),
        "can_rescue": float(pair and not first["correct"]),
        "spoil": float(pair and first["correct"] and selected["correct"] is False),
        "can_spoil": float(pair and first["correct"]),
        "failed_after_correct": float(pair and first["correct"] and selected["status"] != "ok"),
        "extra_tokens": result["extra_tokens"],
        "known_total_generated_tokens": first["generated_tokens"] + result["extra_tokens"],
        "unknown_total_usage": float(not first.get("usage_known", True)),
        "searches": result["searches"],
        "latency_ms": first["latency_ms"] + result["extra_latency_ms"],
        **{f"share_{a.lower()}": float(a == action) for a in ACTIONS},
    }


def question_metrics(observations, indices):
    """Bootstrap the same question indices across all policies, after aggregating repeats within each question."""
    by_question = defaultdict(list)
    for qid, _, _, _, metrics in observations:
        by_question[qid].append(metrics)
    names = list(observations[0][-1])
    groups = sorted(by_question)
    data = np.array([[np.mean([m[key] for m in by_question[qid]]) for key in names] for qid in groups])
    draws = np.vstack([data.mean(axis=0), data[indices].mean(axis=1)])
    columns = dict(zip(names, draws.T, strict=True))
    for name, num, den in [
        ("released_error", "wrong_release", "coverage"),
        ("selected_forced_accuracy", "selected_correct", "selected"),
        ("rescue_rate", "rescue", "can_rescue"),
        ("spoil_rate", "spoil", "can_spoil"),
        ("intervention_failure_after_correct", "failed_after_correct", "can_spoil"),
    ]:
        denominator = columns[den]
        columns[name] = np.divide(
            columns[num], denominator, out=np.full_like(denominator, np.nan), where=denominator != 0
        )
    columns["total_generated_tokens"] = np.where(
        columns["unknown_total_usage"] == 0, columns["known_total_generated_tokens"], np.nan
    )
    keys = [
        "utility",
        "correct_delivery",
        "coverage",
        "released_error",
        "first_forced_accuracy",
        "selected_forced_accuracy",
        "rescue_rate",
        "spoil_rate",
        "intervention_failure_after_correct",
        "extra_tokens",
        "total_generated_tokens",
        "known_total_generated_tokens",
        "unknown_total_usage",
        "searches",
        "latency_ms",
        *(f"share_{a.lower()}" for a in ACTIONS),
    ]
    return {k: columns[k] for k in keys}


def interval(values):
    estimate = float(values[0]) if np.isfinite(values[0]) else None
    finite = values[1:][np.isfinite(values[1:])]
    return {
        "estimate": estimate,
        "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if estimate is not None and len(finite) else None,
        "defined_bootstrap_draws": len(finite),
    }


def repeat_report(observations):
    by_context = defaultdict(list)
    by_repeat = defaultdict(list)
    for qid, _, ctx, repeat, metrics in observations:
        by_context[ctx].append(metrics["utility"])
        by_repeat[repeat].append((qid, metrics["utility"]))
    spread = [float(np.std(values, ddof=1)) for values in by_context.values() if len(values) > 1]
    by_repeat_utility = {}
    for repeat, items in sorted(by_repeat.items()):
        averages = defaultdict(list)
        for qid, u in items:
            averages[qid].append(u)
        by_repeat_utility[repeat] = {
            "questions": len(averages),
            "mean_utility": float(np.mean([np.mean(v) for v in averages.values()])),
        }
    return {
        "repeated_contexts": len(spread),
        "mean_within_context_utility_sd": float(np.mean(spread)) if spread else None,
        "by_repeat": by_repeat_utility,
    }


def summarize(observations, seed, bootstrap):
    n_questions = len({item[0] for item in observations["oracle"]})
    indices = np.random.default_rng(seed).integers(n_questions, size=(bootstrap, n_questions))
    metrics = {name: question_metrics(obs, indices) for name, obs in observations.items()}
    return {
        "questions": n_questions,
        "context_repeats": len(observations["oracle"]),
        "policies": {
            policy: {key: interval(value) for key, value in table.items()} for policy, table in metrics.items()
        },
        "oracle_minus_router": {
            name: interval(metrics["oracle"]["utility"] - metrics[name]["utility"])
            for name in ("confidence", "confidence_plus_family")
        },
        "raw_denominators": {
            name: {
                "first_forced_accuracy": len(obs),
                "selected_forced_accuracy": int(sum(item[-1]["selected"] for item in obs)),
                "released_error": int(sum(item[-1]["coverage"] for item in obs)),
                "rescue_rate": int(sum(item[-1]["can_rescue"] for item in obs)),
                "spoil_rate": int(sum(item[-1]["can_spoil"] for item in obs)),
            }
            for name, obs in observations.items()
        },
        "repeat_variation": {name: repeat_report(rows) for name, rows in observations.items()},
    }


def comparison(rows, actions, folds, costs, seed, bootstrap):
    eligible = [r for r in rows if common_support(r, actions)]
    info = {
        "actions": actions,
        "eligible_context_repeats": len(eligible),
        "excluded_context_repeats": len(rows) - len(eligible),
        "forced_abstentions": sum(feasible_action(r, "ANSWER") == "ABSTAIN" for r in eligible),
    }
    observations = defaultdict(list)
    fits = []
    for fold, fit, held, calibrators, pending in calibration_folds(rows, eligible, folds, actions):
        if pending:
            return {**info, "pending": pending}
        train = scored(fit, actions, calibrators, costs)
        test = scored(held, actions, calibrators, costs)
        decisions, routers = fit_and_choose(train, test, actions, seed + fold)
        fits.append(
            {
                "held_fold": fold,
                "fit_questions": len({r["question_id"] for r in fit}),
                "held_questions": len({r["question_id"] for r in held}),
                "routers": routers,
                "isotonic_knots": {
                    a: [c.X_thresholds_.tolist(), c.y_thresholds_.tolist()] for a, c in calibrators.items()
                },
            }
        )
        for name, choices in decisions.items():
            for (row, outcomes), choice in zip(test, choices, strict=True):
                observations[name].append(
                    (
                        row["question_id"],
                        row["family"],
                        row["context_id"],
                        row["repeat_id"],
                        entries(row, outcomes, choice),
                    )
                )
    by_family = {}
    for family in sorted({r["family"] for r in eligible}):
        by_family[family] = summarize(
            {k: [x for x in v if x[1] == family] for k, v in observations.items()}, seed, bootstrap
        )
    return {**info, "fold_fits": fits, "pooled": summarize(observations, seed, bootstrap), "by_family": by_family}


def build_report(rows, costs=None, seed=20261210, bootstrap=1000):
    costs = costs or Costs()
    if bootstrap < 1:
        raise ValueError("At least one bootstrap draw is required")
    if any(r["split"] != "panel" for r in rows):
        raise ValueError("Panel calibration accepts panel questions only")
    folds = grouped_folds(rows, seed)
    pending = any(not common_support(r) for r in rows)
    comparisons = {"four_actions": comparison(rows, ACTIONS, folds, costs, seed, bootstrap)}
    if pending or "pending" in comparisons["four_actions"]:
        comparisons["available_answer"] = comparison(rows, ("ANSWER", "ABSTAIN"), folds, costs, seed, bootstrap)
        for a in ("CHECK", "SEARCH"):
            subset = ("ANSWER", a, "ABSTAIN")
            comparisons[f"available_{a.lower()}"] = comparison(rows, subset, folds, costs, seed, bootstrap)
    return {
        "report_version": 2,
        "scope": "provisional cross-fitted panel",
        "seed": seed,
        "bootstrap_draws": bootstrap,
        "synthetic": rows[0].get("synthetic", False) if rows else None,
        "settings_revision": rows[0]["settings_revision"] if rows else None,
        "lambda": costs.penalty,
        "kappa_T": costs.token,
        "kappa_S": costs.search,
        "release_threshold": costs.threshold,
        "method": (
            "Each question has equal weight. Two family-stratified, question-grouped folds. "
            "Every policy abstains after a terminal first-answer failure and retains the first-answer costs. "
            "All policies use the same eligible context repeats and question weights. The random control permutes "
            "the family router's actions among usable first answers within held-fold family and question multiplicity. "
            "Percentile intervals resample questions, conditional on fitted calibrators and thresholds. "
            "Released error is null at zero coverage. Pending branches and unknown intervention costs are counted "
            "and excluded from their common-support comparisons. Failed interventions with known costs withhold "
            "and pay their cost. A token total with unknown usage is null. The known token count is a lower bound. "
            "Forced accuracy counts malformed or failed answers as incorrect. First-answer accuracy covers all "
            "eligible context repeats and selected-answer accuracy covers non-abstaining choices before release."
        ),
        "counts": counts(rows),
        "per_family_counts": {
            f: counts([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})
        },
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--lambda", type=float, default=3, dest="penalty")
    parser.add_argument("--kappa-t", type=float, default=0.05)
    parser.add_argument("--kappa-s", type=float, default=0.05)
    args = parser.parse_args()
    rows, hashes = read_records(args.records)
    report = build_report(rows, Costs(args.penalty, args.kappa_t, args.kappa_s), args.seed, args.bootstrap)
    report["input_sha256"] = hashes
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
