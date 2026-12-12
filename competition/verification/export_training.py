"""Export matched SFT and offline GRPO examples from paired primary outcomes.

Use --pilot-report to replay the archived pilot with its held-fold calibration.
Use --dev-calibration and --calibration-sha256 with the fit from eval.calibration.
The training export verifies the frozen dev assignment, generation settings and seed.
Train rows belong to panel or additional_train. Score held-out dev separately.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

from eval.calibration import (
    ASSIGNMENTS_SHA256,
    DEFAULT_ASSIGNMENTS,
    load_artifact,
    load_assignments,
    load_isotonic,
    pinned_bytes,
    require_registered_generation,
)

from eval.paired import Costs, calibrated_result, common_support, grouped_folds, read_records, validate_records
from eval.panel_repeats import TIE_ORDER, _winner
from eval.policy import ACTIONS, policy_messages

TIE_TOLERANCE = 0.02


def training_rows(rows, calibrators, costs, *, question_folds=None):
    """Return matching SFT/GRPO rows and an audit entry for every primary decision slot."""
    if costs != Costs():
        raise ValueError("The policy prompt states costs 3, 0.05, 0.05. Update the shared prompt for other costs.")
    validate_records(rows)
    if not rows or any(r["split"] not in {"panel", "additional_train"} or r["family"] == "transfer" for r in rows):
        raise ValueError("Training inputs must contain only panel and/or additional_train questions")
    primary = sorted((r for r in rows if r["repeat_id"] == 0), key=lambda r: r["context_id"])
    if len(primary) != 2 * len({r["question_id"] for r in rows}):
        raise ValueError("Every included question needs both distinct primary decision slots")

    sft, grpo, audit = [], [], []
    for row in primary:
        if not common_support(row):
            raise ValueError(f"Pending outcome or unknown incremental cost for {row['context_id']}")
        first = row["outcomes"]["ANSWER"]
        receipt = {
            "context_id": row["context_id"],
            "family": row["family"],
            "split": row["split"],
            "branch_status": {a: row["outcomes"][a]["status"] for a in ACTIONS},
        }
        audit.append(receipt)
        if first["status"] != "ok":
            receipt.update(status="forced_abstain", action="ABSTAIN", training_row=None)
            continue
        models = calibrators if question_folds is None else calibrators[question_folds[row["question_id"]]]
        results = {a: calibrated_result(row, a, models, costs) for a in ACTIONS}
        utilities = {a: result["utility"] for a, result in results.items()}
        prices = {
            a: costs.token * result["extra_tokens"] / 1000 + costs.search * result["searches"]
            for a, result in results.items()
        }
        # Include mathematical ties at 0.02 despite floating-point cancellation in the reward.
        rounding_error = 4 * math.ulp(max(1.0, *map(abs, utilities.values())))
        label, _ = _winner(utilities, prices, TIE_TOLERANCE + rounding_error)
        prompt = policy_messages(row["question"], first["answer"], first["confidence"])
        completions = [[{"role": "assistant", "thinking": "", "content": a}] for a in ACTIONS]
        receipt.update(status="exported", training_row=len(sft), action=label, utilities=utilities)
        sft.append({"prompt": [*prompt, *completions[ACTIONS.index(label)]], "reasoning_effort": "low"})
        grpo.append(
            {
                "prompt": prompt,
                "completions": completions,
                "rewards": [utilities[a] for a in ACTIONS],
                "reasoning_effort": "low",
            }
        )
    return sft, grpo, audit


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_training_ids(rows):
    # Both manifests contain only question IDs and the fixed family/partition assignment.
    root = DEFAULT_ASSIGNMENTS.parent
    manifest = json.loads((root / "assignment-manifest.json").read_bytes())
    ranking = json.loads(pinned_bytes(root / "training-prefixes.json", manifest["sha256"]["training-prefixes.json"]))
    families = {q: family for family, ids in ranking.items() for q in ids}
    protocol = json.loads(pinned_bytes(root.parent / "panel/protocol.json", manifest["panel_protocol_sha256"]))
    panel = set(protocol["question_ids"])
    for row in rows:
        q = row["question_id"]
        if families.get(q) != row["family"] or row["split"] != ("panel" if q in panel else "additional_train"):
            raise ValueError("Training record differs from the registered question membership")


def export(records, calibration, output, *, pilot, calibration_sha256=None):
    rows, hashes = read_records(records)
    if not rows:
        raise ValueError("Expected paired outcomes")
    if pilot:
        spec_bytes = calibration.read_bytes()
        spec = json.loads(spec_bytes)
        if spec.get("scope") != "provisional cross-fitted panel" or "comparisons" not in spec:
            raise ValueError("Pilot preview requires the full archived panel-report.json with fitted curves")
        if rows[0].get("synthetic", False):
            raise ValueError("Pilot preview requires real panel records")
        calibration_sha256 = hashlib.sha256(spec_bytes).hexdigest()
    else:
        require_registered_generation(rows)
        if not calibration_sha256:
            raise ValueError("Training export requires the frozen --calibration-sha256")
        spec = load_artifact(calibration, calibration_sha256)
    costs = Costs(spec["lambda"], spec["kappa_T"], spec["kappa_S"])
    if spec["settings_revision"] != rows[0]["settings_revision"] or spec["release_threshold"] != costs.threshold:
        raise ValueError("Calibration and input settings or release threshold do not match")
    question_ids = {r["question_id"] for r in rows}
    folds = None
    if pilot:
        if spec["input_sha256"] != hashes or any(r["split"] != "panel" for r in rows):
            raise ValueError("Pilot preview requires the exact paired inputs of the provisional report")
        folds = grouped_folds(rows, spec["seed"])
        fits = spec["comparisons"]["four_actions"]["fold_fits"]
        if len(fits) != 2 or {f["held_fold"] for f in fits} != {0, 1}:
            raise ValueError("Pilot report requires both held-question folds")
        models = {}
        for fit in fits:
            fold = fit["held_fold"]
            held = sum(value == fold for value in folds.values())
            if fit["held_questions"] != held or fit["fit_questions"] != len(question_ids) - held:
                raise ValueError("Pilot fold question counts differ from the report")
            models[fold] = load_isotonic(fit["isotonic_knots"])
    else:
        assignment = load_assignments(DEFAULT_ASSIGNMENTS, ASSIGNMENTS_SHA256)
        fit_ids = {q for q, r in assignment.items() if r["partition"] == "calibration"}
        if (
            spec["synthetic"] != bool(rows[0].get("synthetic", False))
            or spec["assignment_sha256"] != ASSIGNMENTS_SHA256
            or set(spec["calibration_question_ids"]) != fit_ids
            or question_ids.intersection(assignment)
            or spec["generation_seed"] != rows[0]["seed"]
        ):
            raise ValueError("Training inputs or calibration differ from the frozen development fit")
        _verify_training_ids(rows)
        models = load_isotonic(spec["isotonic_knots"])
    sft, grpo, audit = training_rows(rows, models, costs, question_folds=folds)
    manifest = {
        "version": 1,
        "mode": "pilot-preview" if pilot else "training",
        "input_sha256": hashes,
        "calibration_sha256": calibration_sha256,
        "settings_revision": rows[0]["settings_revision"],
        "generation_seed": rows[0]["seed"],
        "lambda": costs.penalty,
        "kappa_T": costs.token,
        "kappa_S": costs.search,
        "release_threshold": costs.threshold,
        "repeat_id": 0,
        "sft_tolerance": TIE_TOLERANCE,
        "price_tie_order": TIE_ORDER,
        "completion_order": ACTIONS,
        "questions": len(question_ids),
        "primary_contexts": len(audit),
        "extra_repeat_rows_excluded": len(rows) - len(audit),
        "examples_per_arm": len(sft),
        "forced_abstentions": len(audit) - len(sft),
        "sft_label_counts": Counter(r["action"] for r in audit if r["status"] == "exported"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        files = {"sft.jsonl": sft, "grpo.jsonl": grpo, "audit.jsonl": audit}
        for name, records_out in files.items():
            with (stage / name).open("w", encoding="utf-8", newline="\n") as stream:
                stream.writelines(_json(record) for record in records_out)
        manifest["output_sha256"] = {name: _sha(stage / name) for name in files}
        (stage / "manifest.json").write_bytes(_json(manifest).encode())
        try:
            stage.rename(output)
        except OSError:
            if (
                not output.is_dir()
                or {p.name for p in output.iterdir()} != {*files, "manifest.json"}
                or not all((output / p.name).is_file() and _sha(output / p.name) == _sha(p) for p in stage.iterdir())
            ):
                raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot-report", type=Path)
    group.add_argument("--dev-calibration", type=Path)
    parser.add_argument("--calibration-sha256", help="Expected SHA-256 from the immutable dev fit receipt")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = export(
        args.records,
        args.pilot_report or args.dev_calibration,
        args.output,
        pilot=args.pilot_report is not None,
        calibration_sha256=args.calibration_sha256,
    )
    sys.stdout.write(_json(manifest))


if __name__ == "__main__":
    main()
