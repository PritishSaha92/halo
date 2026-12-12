"""Rotate the held execution at each repeated prefix, with release calibration fixed by question fold."""

from collections import Counter, defaultdict

import numpy as np

from .paired import ACTIONS, common_support, feasible_action
from .panel_report import entries, scored
from .panel_uncertainty import population_tables

TIE_ORDER = ("ANSWER", "ABSTAIN", "CHECK", "SEARCH")


def _winner(values, prices, tolerance):
    maximum = max(values.values())
    candidates = [a for a in TIE_ORDER if a in values and values[a] >= maximum - tolerance]
    return min(candidates, key=prices.__getitem__), len(candidates)


def repeat_diagnostic(rows, repeat_ids, folds, calibrators, costs, seed, bootstrap):
    groups = defaultdict(dict)
    for row in rows:
        if row["question_id"] in repeat_ids:
            groups[row["context_id"]][row["repeat_id"]] = row
    observations, diagnostics = defaultdict(list), []
    reasons = Counter()
    expected = 2 * len(repeat_ids)
    for qid in sorted(repeat_ids):
        for slot in (0, 1):
            versions = groups[f"{qid}/a{slot}"]
            if set(versions) != {0, 1, 2}:
                reasons["missing_repeat"] += 1
                continue
            if any(not common_support(r, ACTIONS) for r in versions.values()):
                reasons["unresolved_branch_or_usage"] += 1
                continue
            labels = tuple(a for a in TIE_ORDER if feasible_action(versions[0], a) == a)
            outcomes = [
                out for _, out in scored([versions[i] for i in range(3)], ACTIONS, calibrators[folds[qid]], costs)
            ]
            utilities = [{a: out[a]["utility"] for a in labels} for out in outcomes]
            prices = [
                {a: costs.token * out[a]["extra_tokens"] / 1000 + costs.search * out[a]["searches"] for a in labels}
                for out in outcomes
            ]
            winners = [_winner(u, c, 0)[0] for u, c in zip(utilities, prices, strict=True)]
            cheaper_winners = [_winner(u, c, 0.02) for u, c in zip(utilities, prices, strict=True)]
            dispersion = {
                f"within_prefix_sd_{a.lower()}": float(np.std([out[a]["utility"] for out in outcomes], ddof=1))
                for a in ACTIONS
            }
            for held, row in sorted(versions.items()):
                select = [i for i in range(3) if i != held]
                u = {a: np.mean([utilities[i][a] for i in select]) for a in labels}
                c = {a: np.mean([prices[i][a] for i in select]) for a in labels}
                strict, strict_ties = _winner(u, c, 0)
                cheap, near_ties = _winner(u, c, 0.02)
                decision = {
                    "choose_two": strict,
                    "choose_two_cheaper_002": cheap,
                    "oracle": winners[held],
                    "oracle_cheaper_002": cheaper_winners[held][0],
                    "answer": "ANSWER",
                }
                for policy, action in decision.items():
                    observations[policy].append((row, entries(row, outcomes[held], action)))
                answer = outcomes[held]["ANSWER"]["utility"]
                delta = utilities[held][strict] - answer
                diagnostics.append(
                    (
                        row,
                        {
                            "utility": delta,
                            **dispersion,
                            "held_top_tie_within_002": float(cheaper_winners[held][1] > 1),
                            "agreement_with_held_cheaper_winner": float(cheap == cheaper_winners[held][0]),
                            "agreement_with_held_strict_winner": float(strict == winners[held]),
                            "two_selection_executions_agree": float(winners[select[0]] == winners[select[1]]),
                            "singleton_action": float(len(labels) == 1),
                            "selection_exact_top_tie": float(strict_ties > 1),
                            "selection_top_tie_within_002": float(near_ties > 1),
                            "selection_all_actions_equal": float(
                                len(labels) > 1 and min(u.values()) == max(u.values())
                            ),
                            "selection_all_actions_within_002": float(
                                len(labels) > 1 and max(u.values()) - min(u.values()) <= 0.02
                            ),
                            "gain_vs_answer": float(delta > 0),
                            "loss_vs_answer": float(delta < 0),
                            "positive_gain_magnitude": max(0.0, delta),
                            "negative_loss_magnitude": min(0.0, delta),
                        },
                    )
                )
    result = {
        "expected_prefixes": expected,
        "scored_prefixes": len(diagnostics) // 3,
        "excluded_prefixes_by_reason": dict(reasons),
        "interpretation": "Privileged repeated-prefix diagnostic. ANSWER and ABSTAIN reuse the fixed first answer across executions.",
    }
    if diagnostics:
        contrasts = [
            ("choose_two", "oracle"),
            ("choose_two_cheaper_002", "oracle"),
            ("choose_two_cheaper_002", "oracle_cheaper_002"),
            ("choose_two", "answer"),
            ("choose_two_cheaper_002", "answer"),
        ]
        result["policies"] = population_tables(observations, seed, bootstrap, contrasts)
        by_rotation = {}
        for held in (0, 1, 2):
            by_policy = {}
            for name, records in observations.items():
                by_question = defaultdict(list)
                for row, m in records:
                    if row["repeat_id"] == held:
                        by_question[row["question_id"]].append(m["utility"])
                by_policy[name] = float(np.mean([np.mean(v) for v in by_question.values()]))
            by_rotation[held] = by_policy
        result["mean_utilities_by_held_execution"] = by_rotation
        for name, subset in (
            ("all_prefixes", diagnostics),
            ("decision_capable", [(r, m) for r, m in diagnostics if not m["singleton_action"]]),
        ):
            if subset:
                result[name] = population_tables({"rotation": subset}, seed, bootstrap, [])
    return result
