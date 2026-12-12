"""Run the pinned live evaluator from an offline package on one B200."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "competition/verification/replication/saturday-protocol.json"


def command(data, policy, seed, output, cohort="test", *, engine="/usr/local/bin/python", timeout=7200):
    plan = json.loads(PROTOCOL.read_bytes())
    if policy not in plan["live"]["policies"] or cohort not in {"fresh", "test"}:
        raise ValueError("Unknown policy or cohort")
    if output.exists() or output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside the checkout")
    if not 0 < timeout <= plan["live"]["cutoff_seconds"]:
        raise ValueError("Invalid evaluation deadline")
    base = policy == "base"
    calibration = data / (policy + ".json")
    files = {calibration: plan["base_calibration_sha256" if base else "policy_calibration_sha256"]}
    if not base:
        files[data / "adapter/adapter_config.json"] = plan["adapter_config_sha256"]
        files[data / "adapter/adapter_model.safetensors"] = plan["weights_sha256"]
    for path, expected in files.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Package checksum mismatch for {path.name}")
    args = [
        sys.executable,
        "-m",
        "eval.judge",
        "--engine-python",
        engine,
        "--cohort",
        cohort,
        "--questions",
        str(data / cohort / "questions.jsonl"),
        "--gold",
        str(data / cohort / "gold.jsonl"),
        "--index",
        str(data / "retrieval"),
        "--calibration",
        str(calibration),
        "--calibration-sha256",
        files[calibration],
        "--seed",
        "0",
        "--generation-seed",
        str(seed),
        "--first-slot",
        "0",
        "--output-dir",
        str(output),
        "--timeout",
        str(timeout),
    ]
    if not base:
        args.extend(["--adapter", str(data / "adapter"), "--adapter-config-sha256", plan["adapter_config_sha256"]])
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--generation-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("test", "fresh"), default="test")
    a = parser.parse_args()
    args = command(a.data.resolve(), a.policy, a.generation_seed, a.output.resolve(), a.cohort)
    subprocess.run(args, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
