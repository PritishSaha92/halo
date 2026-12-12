"""Retain verified, inference-ready adapters independently of the trainer's rotating checkpoints."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

from competition.verification.smoke.train import ADAPTER_FILES, _publish_adapter
from competition.verification.training.prepare import sha

MILESTONES = {"epoch-1": 1, "final": 2}


def step_for(epoch, maximum):
    if type(maximum) is not int or maximum <= 0 or maximum % 2:
        raise ValueError("Expected the frozen two equal epochs in the Halo training schedule")
    return maximum * epoch // 2


def verify_adapter(target, name, identity):
    data = json.loads((target / "receipt.json").read_bytes())
    epoch = MILESTONES[name]
    if (
        data["identity"] != identity
        or data["milestone"] != name
        or data["epoch"] != epoch
        or data["global_step"] != step_for(epoch, data["max_steps"])
        or set(data["adapter_sha256"]) != set(ADAPTER_FILES)
        or {p.name for p in target.iterdir()} != {*ADAPTER_FILES, "receipt.json"}
        or any(sha(target / f) != data["adapter_sha256"][f] for f in ADAPTER_FILES)
        or data["source_files"]["adapter_model.safetensors"] != data["adapter_sha256"]["adapter_model.safetensors"]
    ):
        raise ValueError(f"Retained {name} adapter or run identity differs from its receipt")
    return data


def retain(checkpoint, target, name, cfg, identity):
    epoch = MILESTONES[name]
    state_file = checkpoint / "trainer_state.json"
    state = json.loads(state_file.read_bytes())
    step = state["global_step"]
    if (
        checkpoint.name != f"checkpoint-{step}"
        or step != step_for(epoch, state["max_steps"])
        or not math.isclose(state["epoch"], epoch, rel_tol=0, abs_tol=1e-8)
    ):
        raise ValueError(f"Checkpoint does not represent the completed {name} boundary")
    raw = {f: sha(checkpoint / f) for f in ADAPTER_FILES}
    base = {
        "milestone": name,
        "epoch": epoch,
        "global_step": step,
        "max_steps": state["max_steps"],
        "identity": identity,
        "source_files": raw,
        "source_trainer_state_sha256": sha(state_file),
    }
    updates = [r for r in state.get("log_history", []) if "loss" in r and "step" in r]
    norms = [float(r["grad_norm"]) for r in updates if r.get("grad_norm") is not None]
    finite = [x for x in norms if math.isfinite(x)]
    skipped = max((int(r.get("nonfinite_steps_skipped", 0)) for r in state.get("log_history", [])), default=0)
    clip = cfg.get("max_grad_norm", 1.0)
    base["optimizer"] = {
        "global_steps": step,
        "nonfinite_steps_skipped": skipped,
        "applied_steps": step - skipped,
        "measured_grad_norms": len(norms),
        "nonfinite_grad_norms": len(norms) - len(finite),
        "maximum_finite_grad_norm": max(finite, default=None),
        "clip_threshold": clip,
        "fraction_over_clip": sum(x > clip for x in finite) / len(finite) if finite and clip > 0 else None,
    }
    if target.exists():
        prev = verify_adapter(target, name, identity)
        if any(prev[k] != v for k, v in base.items()):
            raise ValueError(f"Refusing to replace a different retained {name} checkpoint")
        return prev
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "ready"
        _publish_adapter(checkpoint, stage, cfg, dict(base))
        (stage / "smoke-receipt.json").rename(stage / "receipt.json")
        verify_adapter(stage, name, identity)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir() or sha(target / "receipt.json") != sha(stage / "receipt.json"):
                raise
    return verify_adapter(target, name, identity)


def reconcile(checkpoints, retained, cfg, identity, global_step, max_steps):
    """Recover an interrupted publication at an epoch boundary; reject an irrecoverable rotated milestone."""
    for name, epoch in MILESTONES.items():
        step = step_for(epoch, max_steps)
        dest = retained / name
        source = checkpoints / f"checkpoint-{step}"
        if dest.exists():
            prev = verify_adapter(dest, name, identity)
            if prev["global_step"] != step or step > global_step:
                raise ValueError(f"Retained {name} is ahead of this resume point or has a different schedule")
        if step <= global_step:
            if (source / "trainer_state.json").is_file():
                retain(source, dest, name, cfg, identity)
            elif not dest.exists():
                raise ValueError(f"Missing {name} adapter and complete boundary checkpoint at step {step}")


def verification(retained, identity):
    records = {name: verify_adapter(retained / name, name, identity) for name in MILESTONES}
    if records["epoch-1"]["max_steps"] != records["final"]["max_steps"]:
        raise ValueError("Retained adapters came from different two-epoch schedules")
    return {
        name: {
            "global_step": r["global_step"],
            "receipt_sha256": sha(retained / name / "receipt.json"),
            "adapter_sha256": r["adapter_sha256"],
        }
        for name, r in records.items()
    }


def verify_archived(retained, complete, expected_sha256):
    if sha(complete) != expected_sha256:
        raise ValueError("Training completion receipt SHA-256 mismatch")
    record = json.loads(complete.read_bytes())
    actual = verification(retained, record["identity"])
    if record["adapters"] != actual:
        raise ValueError("Downloaded adapters differ from the pinned independent completion receipt")
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Verify downloaded epoch-one/final adapters against the independent receipt."
    )
    p.add_argument("--retained", type=Path, required=True)
    p.add_argument("--completion", type=Path, required=True)
    p.add_argument("--completion-sha256", required=True)
    args = p.parse_args()
    sys.stdout.write(json.dumps(verify_archived(args.retained, args.completion, args.completion_sha256)) + "\n")
