"""Apply serialized dev operating points to complete, paired primary contexts."""

import json
from collections import Counter
from pathlib import Path

from competition.verification.generation.model import digest
from eval.calibration import (
    GENERATION_SEED,
    RISK_TARGETS,
    load_isotonic,
    pinned_bytes,
    require_cohort,
    require_decisions,
)
from eval.paired import ACTIONS, Costs, calibrated_result, common_support, counts
from eval.panel_report import entries
from eval.panel_uncertainty import population_tables

SPLIT_MANIFEST = Path(__file__).resolve().parents[1] / "competition/verification/data/split-manifest.json"


def require_held_inventory(rows, path, sha256, partition):
    if partition not in ("test", "transfer"):
        raise ValueError("Held inventory requires a test or transfer cohort")
    registered = json.loads(SPLIT_MANIFEST.read_bytes())["sha256"][f"questions/{partition}.jsonl"]
    if sha256 != registered:
        raise ValueError("Held cohort SHA-256 differs from the registered split inventory")
    inventory = [json.loads(s) for s in pinned_bytes(path, sha256).splitlines()]
    by_id = {r["question_id"]: r for r in inventory}
    if len(by_id) != len(inventory) or {r["question_id"] for r in rows} != set(by_id):
        raise ValueError("Scored question IDs differ from pinned cohort")
    for row in rows:
        spec = by_id[row["question_id"]]
        if (
            row["family"] != spec["family"]
            or row["split"] != spec["split"]
            or ("question" in spec and row["question"] != spec["question"])
        ):
            raise ValueError("Paired outcome differs from pinned cohort family, split or question")


def require_deployment(rows, assignments, assignment_sha256, partition, spec, policy):
    if partition not in ("selection", "test", "transfer"):
        raise ValueError("Production scoring requires a held-out partition")
    require_cohort(rows, assignments, partition)
    seen = {q for q, a in assignments.items() if a["partition"] == "calibration"}
    if seen != set(spec["calibration_question_ids"]) or seen.intersection(r["question_id"] for r in rows):
        raise ValueError("Scored cohort overlaps fitting questions or frozen calibration IDs differ")
    if (
        spec["assignment_sha256"] != assignment_sha256
        or spec["settings_revision"] != rows[0]["settings_revision"]
        or spec["generation_seed"] != rows[0]["seed"]
        or spec["synthetic"] != bool(rows[0].get("synthetic", False))
    ):
        raise ValueError("Frozen dev assignment or generation provenance differs from scoring data")
    if spec["policy"] is None or any(
        policy[k] != spec["policy"][k] for k in ("policy", "policy_revision", "seed", "rendered_template_sha256")
    ):
        raise ValueError("Operating thresholds belong to a different policy revision, seed or template")


def frozen_score(rows, decisions, spec, bootstrap=10000, *, chosen_only=False):
    require_decisions(rows, decisions)
    for d in decisions.values():
        if d["policy_call"] and d["completion_ids"] != spec["policy"]["completion_ids"]:
            raise ValueError("Scored completion IDs differ from threshold tuning")
    curves = load_isotonic(spec["isotonic_knots"])
    costs = Costs(spec["lambda"], spec["kappa_T"], spec["kappa_S"])
    thresholds = {
        "primary": spec["release_threshold"],
        **{name: spec["risk_thresholds"][name]["threshold"] for name in RISK_TARGETS},
    }
    groups = {k: [] for k in thresholds}
    missing = Counter()
    missing_by_family = {r["family"]: Counter() for r in rows}
    for r in rows:
        action = decisions[r["context_id"]]["action"]
        comparison = (action,) if chosen_only and action is not None else ACTIONS
        if not common_support(r, comparison):
            reason = (
                "pending_first"
                if r["outcomes"]["ANSWER"]["status"] == "missing"
                else "pending_or_unknown_intervention_cost"
            )
            missing[reason] += 1
            missing_by_family[r["family"]][reason] += 1
            continue
        for name, cut in thresholds.items():
            result = calibrated_result(r, action, curves, costs, threshold=float("inf") if cut is None else cut)
            m = entries(r, {action: result}, action)
            # Failed queries and failed retrievals have no reading call.
            search = r["outcomes"]["SEARCH"]
            m["extra_generation_calls"] = int(action == "CHECK") + int(action == "SEARCH") * (
                1 + int(search["status"] == "ok" or search.get("failed_stage") == "READ")
            )
            m["policy_scoring_requests"] = int(decisions[r["context_id"]]["policy_call"])
            if "policy_latency_ms" in decisions[r["context_id"]]:
                m["policy_latency_ms"] = decisions[r["context_id"]]["policy_latency_ms"]
                m["latency_including_policy_ms"] = m["latency_ms"] + m["policy_latency_ms"]
            groups[name].append((r, m))
    if groups["primary"]:
        table = population_tables(groups, GENERATION_SEED, bootstrap, [])
    else:
        table = {"pooled": {"questions": 0, "context_repeats": 0, "policies": {}}, "by_family": {}}
    for scope in [table["pooled"], *table["by_family"].values()]:
        for name, target in RISK_TARGETS.items():
            if name in scope["policies"]:
                risk = scope["policies"][name]["released_error"]["estimate"]
                scope["policies"][name]["target_met"] = None if risk is None else risk <= target
    keys = sorted((r["context_id"], r["repeat_id"]) for r, _ in groups["primary"])
    return {
        "scope": "production frozen dev calibration",
        "primary_costs": {"lambda": costs.penalty, "kappa_T": costs.token, "kappa_S": costs.search},
        "operating_thresholds": thresholds,
        "risk_targets": RISK_TARGETS,
        "common_support_sha256": digest(keys),
        "unavailable": dict(missing),
        "unavailable_by_family": {family: dict(reasons) for family, reasons in sorted(missing_by_family.items())},
        "physical_counts": counts(rows),
        "bootstrap_draws": bootstrap,
        "bootstrap_seed": GENERATION_SEED,
        "bootstrap_unit": "whole question within family; identical draws at all operating points",
        **table,
    }
