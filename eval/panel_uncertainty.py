"""Family-stratified paired question intervals for deployed policies and repeated-prefix diagnostics."""

from collections import defaultdict

import numpy as np

from .panel_report import interval

RATIOS = {
    "released_error": ("wrong_release", "coverage"),
    "selected_forced_accuracy": ("selected_correct", "selected"),
    "gain_given_gain_vs_answer": ("positive_gain_magnitude", "gain_vs_answer"),
    "loss_given_loss_vs_answer": ("negative_loss_magnitude", "loss_vs_answer"),
    "rescue_rate": ("rescue", "can_rescue"),
    "spoil_rate": ("spoil", "can_spoil"),
    "intervention_failure_after_correct": ("failed_after_correct", "can_spoil"),
}


def _question_draws(families, seed, samples):
    weights = np.zeros((samples, len(families)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for family in sorted(set(families)):
        positions = np.flatnonzero(np.asarray(families) == family)
        # The multinomial counts are a bootstrap draw of n whole questions with replacement.
        weights[:, positions] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), samples)
    return np.vstack((np.ones(len(families)), weights)) / len(families)


def summarize_policy_observations(observations, seed, samples, contrasts):
    """Average contexts within questions before applying the same draws to every policy and contrast."""
    if not observations:
        return {"questions": 0, "policies": {}, "contrasts": {}}
    reference = next(iter(observations.values()))
    keys = [(r["context_id"], r["repeat_id"]) for r, _ in reference]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated context in paired summary")
    family_by_q = {r["question_id"]: r["family"] for r, _ in reference}
    identifiers = sorted(family_by_q)
    weights = _question_draws([family_by_q[q] for q in identifiers], seed, samples)
    result, utilities = {}, {}
    for policy, records in observations.items():
        if [(r["context_id"], r["repeat_id"]) for r, _ in records] != keys:
            raise ValueError("Policies were scored on different context/repeat keys")
        grouped = defaultdict(list)
        fields = list(records[0][1])
        for row, metrics in records:
            grouped[row["question_id"]].append([metrics[k] for k in fields])
        per_question = np.array([np.mean(grouped[q], axis=0) for q in identifiers])
        draws = weights @ per_question
        columns = dict(zip(fields, draws.T, strict=True))
        for key, (num, den) in RATIOS.items():
            if num in columns:
                columns[key] = np.divide(
                    columns[num], columns[den], where=columns[den] > 0, out=np.full_like(columns[num], np.nan)
                )
        if "unknown_total_usage" in columns:
            columns["total_generated_tokens"] = np.where(
                columns["unknown_total_usage"] == 0, columns["known_total_generated_tokens"], np.nan
            )
        result[policy] = {key: interval(value) for key, value in columns.items()}
        utilities[policy] = columns["utility"]
    return {
        "questions": len(identifiers),
        "context_repeats": len(keys),
        "policies": result,
        "contrasts": {
            f"{a}_minus_{b}": interval(utilities[a] - utilities[b])
            for a, b in contrasts
            if a in utilities and b in utilities
        },
    }


def population_tables(observations, seed, samples, contrasts):
    families = sorted({row["family"] for records in observations.values() for row, _ in records})
    return {
        "pooled": summarize_policy_observations(observations, seed, samples, contrasts),
        "by_family": {
            f: summarize_policy_observations(
                {k: [p for p in v if p[0]["family"] == f] for k, v in observations.items()},
                seed,
                samples,
                contrasts,
            )
            for f in families
        },
    }


def intervention_substitution(observations, seed, samples):
    """Replace held-out interventions after policy selection, retaining every original context and question."""
    result = {}
    for policy in ("supervised", "supervised_plus_family"):
        counts = defaultdict(int)
        paired = []
        for (row, actual), (answer_row, answer), (abstain_row, abstain) in zip(
            observations[policy], observations["always_answer"], observations["always_abstain"], strict=True
        ):
            keys = {(r["context_id"], r["repeat_id"]) for r in (row, answer_row, abstain_row)}
            if len(keys) != 1:
                raise ValueError("Held intervention substitutions require identical context and repeat keys")
            check, search = bool(actual["share_check"]), bool(actual["share_search"])
            values = {"utility": actual["utility"]}
            for subset, chosen in (("check_or_search", check or search), ("check", check), ("search", search)):
                counts[subset] += int(chosen)
                values[f"share_{subset}"] = float(chosen)
                for substitute, fixed in (("answer", answer), ("abstain", abstain)):
                    values[f"{subset}_actual_minus_replace_with_{substitute}"] = (
                        actual["utility"] - fixed["utility"] if chosen else 0.0
                    )
            paired.append((row, values))
        table = summarize_policy_observations({policy: paired}, seed, samples, [])
        result[policy] = {
            "questions": table["questions"],
            "contexts": table["context_repeats"],
            "chosen_contexts": dict(counts),
            "estimates": table["policies"][policy],
        }
    return result
