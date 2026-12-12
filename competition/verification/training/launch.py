"""Verify a prepared real-data arm and its two durable adapters, or execute one training seed."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import yaml
from filelock import FileLock

from competition.verification.training.checkpoints import verification
from competition.verification.training.prepare import ARMS, ROOT, SEEDS, sha, verified_export


def require_halo_runtime():
    installed = version("halo")
    if installed != "1.3.1":
        raise ValueError(f"Real training requires Halo 1.3.1 in the training image, found {installed}")
    return installed


def write_once(path, data):
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Published {path.name} differs from the requested run")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "ready"
        with temp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        temp.rename(path)


def plan(root, arm, seed, expected):
    configs = root / "configs"
    inputs = configs / "inputs.json"
    if sha(inputs) != expected:
        raise ValueError("Training setup SHA-256 differs from the immutable handoff")
    prepared = json.loads(inputs.read_bytes())
    if prepared["schema"] != "halo-real-arm-inputs-v1" or any(
        sha(configs / f) != v for f, v in prepared["files"].items()
    ):
        raise ValueError("Prepared config or template checksum differs")
    if any(sha(ROOT / f) != v for f, v in prepared["code_sha256"].items()):
        raise ValueError("Running checkout differs from the prepared source files")
    export = verified_export(Path(prepared["export_dir"]), prepared["export_manifest_sha256"])
    if export["output_sha256"] != prepared["export_hashes"]:
        raise ValueError("Prepared source dataset hashes differ from the export")
    run = root / f"{arm}-s{seed}"
    config = configs / f"{run.name}.yaml"
    cfg = yaml.safe_load(config.read_bytes())
    if Path(cfg["output_dir"]).resolve() != run / "checkpoints" or (cfg["seed"], cfg["data_seed"]) != (seed, seed):
        raise ValueError("Run moved from its configured directory or seed")
    identity = {
        "arm": arm,
        "seed": seed,
        "source_commit": prepared["source_commit"],
        "config_sha256": sha(config),
        "inputs_sha256": expected,
        "export_manifest_sha256": prepared["export_manifest_sha256"],
        "calibration_sha256": export["calibration_sha256"],
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.1",
        "code_sha256": prepared["code_sha256"],
    }
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        "--module",
        "competition.verification.training.worker",
        str(config),
        str(run / "identity.json"),
    ]
    return run, identity, command


def launch(root, arm, seed, expected, *, dry_run=False, verify_only=False, receipt_sha=None):
    run, identity, cmd = plan(root.resolve(), arm, seed, expected)
    if dry_run:
        return {"command": cmd, "identity": identity}
    if verify_only:
        if not (run / "complete.json").is_file():
            raise ValueError("No published completion receipt")
    else:
        run.mkdir(parents=True, exist_ok=True)
    complete = run / "complete.json"
    with FileLock(str(run / "run.lock"), timeout=0):
        if receipt_sha is not None and sha(complete) != receipt_sha:
            raise ValueError("Published training receipt SHA-256 differs")
        if complete.is_file():
            r = json.loads(complete.read_bytes())
            if (
                r["identity"] != identity
                or r["adapters"] != verification(run / "retained", identity)
                or r["runtime_sha256"] != sha(run / "runtime.json")
            ):
                raise ValueError("Training checkpoint hashes no longer match the independent receipt")
            return r
        write_once(run / "identity.json", identity)
        done = run / "process-complete.json"
        if not done.is_file():
            if arm == "sft" and (root / "configs/sft-tokens.jsonl").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "competition.verification.training.sft_dataset",
                        "--run-root",
                        str(root),
                        "--inputs-sha256",
                        expected,
                    ],
                    cwd=ROOT,
                    check=True,
                )
            start = time.monotonic()
            attempt = f"training-{time.time_ns()}"
            log = run / f"{attempt}.log"
            with log.open("xb") as stream:
                outcome = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
            elapsed = time.monotonic() - start
            measurement = {"identity": identity, "log": log.name, "seconds": elapsed, "returncode": outcome.returncode}
            write_once(run / f"{attempt}.json", measurement)
            outcome.check_returncode()
            write_once(done, measurement)
        process = json.loads(done.read_bytes())
        if process["identity"] != identity or process["returncode"] != 0:
            raise ValueError("Successful process receipt differs from this arm or seed")
        adapters = verification(run / "retained", identity)
        record = {
            "identity": identity,
            "adapters": adapters,
            "runtime_sha256": sha(run / "runtime.json"),
            "command": cmd,
            "successful_attempt_seconds": process["seconds"],
            "attempt_receipts": {f.name: sha(f) for f in sorted(run.glob("training-*.json"))},
            "attempt_logs": {f.name: sha(f) for f in sorted(run.glob("training-*.log"))},
        }
        write_once(complete, record)
        return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--inputs-sha256", required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    p.add_argument("--receipt-sha256", help="Expected independent completion receipt upon readback")
    args = p.parse_args()
    result = launch(
        args.run_root,
        args.arm,
        args.seed,
        args.inputs_sha256,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
        receipt_sha=args.receipt_sha256,
    )
    if not args.dry_run:
        result = {**result, "receipt_sha256": sha(args.run_root / f"{args.arm}-s{args.seed}" / "complete.json")}
    sys.stdout.write(json.dumps(result) + "\n")
