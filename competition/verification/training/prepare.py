"""Prepare matched SFT and offline GRPO jobs from a pinned real-outcome training export."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

from competition.verification.generation.model import MODEL, REVISION, digest, load_tokenizer, settings
from eval.calibration import GENERATION_SEED
from eval.paired import Costs
from eval.policy import ACTIONS, MAX_PROMPT_TOKENS, completion_ids

ROOT = Path(__file__).resolve().parents[3]
POLICY_BOUNDARY = ROOT / "eval/reports/policy-token-boundary.json"
ARMS = ("sft", "z_norm", "mean_center")
SEEDS = (0, 1, 2)
EXPORT_FILES = {"sft.jsonl", "grpo.jsonl", "audit.jsonl"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_export(folder, expected):
    if sha(folder / "manifest.json") != expected:
        raise ValueError("Training export manifest SHA-256 differs from the requested revision")
    m = json.loads((folder / "manifest.json").read_bytes())
    if (
        m["mode"] != "training"
        or m["version"] != 1
        or not re.fullmatch("[0-9a-f]{64}", m["calibration_sha256"])
        or m["repeat_id"] != 0
        or m["generation_seed"] != GENERATION_SEED
        or m["settings_revision"] != digest(settings())
        or Costs(m["lambda"], m["kappa_T"], m["kappa_S"]) != Costs()
        or m["release_threshold"] != Costs().threshold
        or m["completion_order"] != list(ACTIONS)
        or m["sft_tolerance"] != 0.02
        or m["primary_contexts"] != 2 * m["questions"]
        or m["examples_per_arm"] < 1
        or m["examples_per_arm"] + m["forced_abstentions"] != m["primary_contexts"]
        or set(m["output_sha256"]) != EXPORT_FILES
        or any(sha(folder / f) != m["output_sha256"][f] for f in EXPORT_FILES)
    ):
        raise ValueError("Expected a matching production training export with intact SFT, GRPO and audit files")
    return m


def sft_token_row(tokenizer, turns, prefix, suffix, target):
    full = tokenizer.apply_chat_template(
        turns, tokenize=True, add_generation_prompt=False, return_dict=False, reasoning_effort="low"
    )
    ids = prefix + suffix
    if full[-len(ids) :] != ids or (len(full) > len(ids) and len(prefix) != MAX_PROMPT_TOKENS):
        raise ValueError("SFT and GRPO differ beyond the registered left truncation")
    supervised = tokenizer.encode(
        f"<|start|>assistant<|channel|>final<|message|>{target}<|return|>", add_special_tokens=False
    )
    if not supervised or suffix[-len(supervised) :] != supervised:
        raise ValueError("SFT supervision must cover the closed final-channel marker and action")
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * (len(ids) - len(supervised)) + supervised,
    }, len(full) - len(ids)


def verify_examples(folder, m, tokenizer, token_file):
    audit = [json.loads(line) for line in (folder / "audit.jsonl").read_bytes().splitlines()]
    exported = [r for r in audit if r["status"] == "exported"]
    if (
        len(audit) != m["primary_contexts"]
        or len(exported) != m["examples_per_arm"]
        or len({r["context_id"] for r in audit}) != len(audit)
        or any(r["split"] not in {"panel", "additional_train"} for r in audit)
        or any(r["status"] not in {"exported", "forced_abstain"} for r in audit)
    ):
        raise ValueError("Training audit has inconsistent slots or contains held-out examples")
    bounds = Counter()
    completion_lengths = Counter()
    with (
        token_file.open("wb") as tokens,
        (folder / "sft.jsonl").open(encoding="utf8") as sft,
        (folder / "grpo.jsonl").open(encoding="utf8") as grpo,
    ):
        for i, (entry, s, g) in enumerate(zip(exported, sft, grpo, strict=True)):
            s, g = json.loads(s), json.loads(g)
            target = entry["action"]
            if (
                s["prompt"][:-1] != g["prompt"]
                or s["prompt"][-1] != g["completions"][ACTIONS.index(target)][0]
                or [c[0]["content"] for c in g["completions"]] != list(ACTIONS)
                or g["rewards"] != [entry["utilities"][a] for a in ACTIONS]
                or s["reasoning_effort"] != g["reasoning_effort"]
                or g["reasoning_effort"] != "low"
                or i != entry["training_row"]
            ):
                raise ValueError(f"Training arms or audit differ at row {i}")
            prefix, suffix = completion_ids(tokenizer, g["prompt"])
            row, trimmed = sft_token_row(tokenizer, s["prompt"], prefix, suffix[target], target)
            tokens.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            bounds["left_truncated_sft_rows"] += int(trimmed > 0)
            bounds["max_raw_prefix"] = max(bounds["max_raw_prefix"], len(prefix) + trimmed)
            bounds["max_sft_tokens"] = max(bounds["max_sft_tokens"], len(row["input_ids"]))
            bounds["max_grpo_prefix"] = max(bounds["max_grpo_prefix"], len(prefix))
            for action, tail in suffix.items():
                completion_lengths[action] = max(completion_lengths[action], len(tail))
    if not bounds["left_truncated_sft_rows"]:
        token_file.unlink()
    return {**bounds, "max_completion_tokens_by_action": dict(completion_lengths)}


def prepare(export, expected, root, tokenizer, *, source_commit=None):
    export, root = export.resolve(), root.resolve()
    if root.is_relative_to(ROOT) or root.is_relative_to(export):
        raise ValueError("Choose a private run root outside the checkout and source export")
    m = verified_export(export, expected)
    template = tokenizer.chat_template.encode()
    token_receipt = json.loads(POLICY_BOUNDARY.read_bytes())
    if hashlib.sha256(template).hexdigest() != token_receipt["date_pinned_template_sha256"]:
        raise ValueError("Training template differs from the registered policy boundary")
    root.mkdir(parents=True, exist_ok=True)
    configs = root / "configs"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        bounds = verify_examples(export, m, tokenizer, stage / "sft-tokens.jsonl")
        (stage / "policy.jinja").write_bytes(template)
        for arm in ARMS:
            recipe = yaml.safe_load((ROOT / "competition/verification/smoke" / f"{arm}.yaml").read_bytes())
            if (recipe["model_name_or_path"], recipe["model_revision"]) != (MODEL, REVISION):
                raise ValueError(f"Unpinned training recipe for {arm}")
            for seed in SEEDS:
                name = f"{arm}-s{seed}"
                cfg = dict(
                    recipe,
                    dataset=[str(export / ("sft.jsonl" if arm == "sft" else "grpo.jsonl"))],
                    chat_template=str(configs / "policy.jinja"),
                    output_dir=str(root / name / "checkpoints"),
                    seed=seed,
                    data_seed=seed,
                    eval_strategy="no",
                    resume_from_checkpoint=True,
                    enable_efficiency_metrics=True,
                    log_level="info",
                    disable_tqdm=True,
                )
                if arm == "sft" and bounds["left_truncated_sft_rows"]:
                    cfg["dataset"] = str(root / "sft-preprocessed")
                if arm != "sft":
                    cfg.update(best_completion_emphasis=0.0, drop_degenerate_groups=False)
                (stage / f"{name}.yaml").write_bytes(yaml.safe_dump(cfg, sort_keys=False).encode())
        code = sorted((ROOT / "competition/verification/training").glob("*.py"))
        code = [p for p in code if not p.name.startswith("test_")]
        code += [
            ROOT / p
            for p in (
                "competition/verification/smoke/train.py",
                "halo/trainers/grpo/objective/advantages.py",
                "scripts/training/sft.py",
                "scripts/training/grpo/offline.py",
            )
        ]
        source = source_commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if not re.fullmatch("[0-9a-f]{40}", source):
            raise ValueError("Use the full commit of the staged training source")
        manifest = {
            "source_commit": source,
            "code_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in code},
            "schema": "halo-real-arm-inputs-v1",
            "export_dir": str(export),
            "export_manifest_sha256": expected,
            "export_hashes": m["output_sha256"],
            "calibration_sha256": m["calibration_sha256"],
            "questions": m["questions"],
            "examples_per_arm": m["examples_per_arm"],
            "forced_abstentions": m["forced_abstentions"],
            "token_bounds": bounds,
            "files": {p.name: sha(p) for p in sorted(stage.iterdir())},
        }
        (stage / "inputs.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
        try:
            stage.rename(configs)
        except OSError:
            if not configs.is_dir() or {p.name: sha(p) for p in configs.iterdir()} != {
                p.name: sha(p) for p in stage.iterdir()
            }:
                raise
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", required=True, type=Path)
    p.add_argument("--export-sha256", required=True)
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--source-commit", help="Exact commit of a staged source bundle when Git metadata is absent")
    args = p.parse_args()
    result = prepare(
        args.export, args.export_sha256, args.run_root, load_tokenizer(), source_commit=args.source_commit
    )
    sys.stdout.write(json.dumps({"inputs_sha256": sha(args.run_root / "configs/inputs.json"), **result}) + "\n")
