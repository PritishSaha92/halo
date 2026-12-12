"""Run the three EP8 smoke arms inside the prepared Halo training container."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open

ROOT = Path("/workspace")
VOLUME = Path("/mnt/halo")
ARMS = ("sft", "z_norm", "mean_center")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "training_provenance.json")


def _write_json(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _command(arm, config, output):
    method = "sft" if arm == "sft" else "grpo/offline"
    return [
        sys.executable,
        "-m",
        "halo.cli",
        "launch",
        method,
        config.as_posix(),
        "-n",
        "8",
        "--root",
        ROOT.as_posix(),
        f"--output_dir={output.as_posix()}",
        "--enable_efficiency_metrics=true",
        "--log_level=info",
        "--disable_tqdm=true",
    ]


def _preflight(run, gpu):
    mounted = VOLUME.resolve(strict=True)
    if not run.resolve().is_relative_to(mounted) or not os.path.ismount(mounted):
        raise RuntimeError(f"The run must be on the persistent volume mounted at {VOLUME}: {run}")
    hardware = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,memory.free,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    devices = list(csv.reader(hardware.splitlines(), skipinitialspace=True))
    if len(devices) != 8 or len({gpu[1] for gpu in devices}) != 8 or any(gpu not in device[0] for device in devices):
        raise RuntimeError(f"Expected eight distinct {gpu} GPUs: {devices}")
    if any(int(gpu[2]) < 0.90 * int(gpu[3]) for gpu in devices):
        raise RuntimeError(f"GPU memory in use ahead of launch: {devices}")
    free = shutil.disk_usage(VOLUME).free
    if free < 20_000_000_000:
        raise RuntimeError(f"Only {free} bytes of scratch available on {VOLUME}")
    check = (
        "import json, torch, psutil; from pathlib import Path; from importlib.metadata import version; "
        "import halo.trainers.grpo.objective.advantages as a; "
        "print(json.dumps(dict(module=str(Path(a.__file__).resolve()), methods=sorted(a.GROUP_ADVANTAGE_METHODS), "
        "whitehalo=version('whitehalo'), cuda_devices=torch.cuda.device_count(), ram_available=psutil.virtual_memory().available)))"
    )
    runtime = json.loads(subprocess.check_output([sys.executable, "-c", check], text=True, cwd=ROOT).splitlines()[-1])
    if (
        runtime["module"] != str(ROOT / "halo/trainers/grpo/objective/advantages.py")
        or "mean_center" not in runtime["methods"]
        or runtime["whitehalo"] != "1.3.1"
        or runtime["cuda_devices"] != 8
    ):
        raise RuntimeError(f"Training runtime mismatch: {runtime}")
    if gpu == "H200":
        # Blackwell's per-link FEC bins are absent on Hopper. Exercise the single-node collective Halo needs.
        exchange = (
            "import os, torch, torch.distributed as d; from datetime import timedelta; "
            "r=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(r); "
            "assert all(torch.cuda.can_device_access_peer(r,p) for p in range(8) if p!=r); "
            "d.init_process_group('nccl', device_id=torch.device('cuda',r), timeout=timedelta(seconds=60)); "
            "x=torch.arange(8,device='cuda')+r*8; y=torch.empty_like(x); d.all_to_all_single(y,x); "
            "assert y.tolist()==[p*8+r for p in range(8)]; d.destroy_process_group()"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=8",
                "--no-python",
                sys.executable,
                "-c",
                exchange,
            ],
            check=True,
            timeout=120,
            cwd=ROOT,
        )
        fabric = {"cuda_peer_pairs": 56, "nccl_all_to_all_ranks": 8, "physical_link_counters": "unmeasured"}
    else:
        fabric = json.loads(
            subprocess.check_output(
                [sys.executable, "scripts/profiling/nvlink_health.py", "--json"], text=True, cwd=ROOT
            )
        )
    return {
        "nvidia_smi": devices,
        "volume": str(VOLUME),
        "scratch_bytes_free": free,
        "runtime": runtime,
        "nvlink": fabric,
        "image_source_commit": os.environ["HALO_SOURCE_COMMIT"],
        "base_image": f"public.ecr.aws/whitecircle/halo:{'hopper' if gpu == 'H200' else 'blackwell'}-1.3.1",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }


def _run_logged(command, logfile):
    sys.stdout.write(shlex.join(command) + "\n")
    sys.stdout.flush()
    with (
        logfile.open("x", encoding="utf8", buffering=1) as log,
        subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        ) as process,
    ):
        for line in process.stdout:
            log.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        if code := process.wait():
            raise subprocess.CalledProcessError(code, command)


def _measurement(logfile, state, config, seconds, hourly, contexts):
    """Recover timing from the rank-zero efficiency callback and step counts from the saved trainer state."""
    times = []
    sizes = {}
    counters = {
        "Num examples": "rows",
        "Num update steps per epoch": "steps_per_epoch",
        "Total train batch size (w. parallel, distributed & accumulation)": "global_batch",
    }
    for line in logfile.read_text(encoding="utf8").splitlines():
        for label, key in counters.items():
            match = re.search(re.escape(label) + r" = ([\d,]+)", line)
            if match:
                # Trainer repeats 'Num examples' for each eval. Keep the training header.
                sizes.setdefault(key, int(match[1].replace(",", "")))
        if "'loss'" in line and (metric := re.search(r"'step_time_seconds':\s*'?([\w.+-]+)", line)):
            times.append(float(metric[1]))
    if not sizes.keys() >= {"rows", "global_batch", "steps_per_epoch"} or not times:
        raise ValueError(f"Missing Halo trainer counts or step timing in {logfile}")
    steps = int(state["global_step"])
    if steps <= 0 or steps != int(state["max_steps"]):
        raise ValueError(f"Final checkpoint is at step {steps} of {state['max_steps']}")
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError(f"Invalid optimizer-step timings in {logfile}")
    skipped = max((int(item.get("nonfinite_steps_skipped", 0)) for item in state["log_history"]), default=0)
    updates = [item for item in state["log_history"] if "loss" in item and "step" in item and "epoch" in item]
    epoch_counts = Counter(math.ceil(item["epoch"]) for item in updates)
    norms = [float(item["grad_norm"]) for item in updates if item.get("grad_norm") is not None]
    finite_norms = [v for v in norms if math.isfinite(v)]
    threshold = config.get("max_grad_norm", 1.0)  # Transformers 5.26 default
    # 6,000 questions yield 12,000 two-first-answer contexts. Scale using the trainer's actual row expansion.
    projected_rows = contexts * sizes["rows"] / 200
    projected_steps = int(config["num_train_epochs"]) * math.ceil(projected_rows / sizes["global_batch"])
    mean = statistics.mean(times)
    return {
        "global_step": steps,
        "applied_optimizer_steps": steps - skipped,
        "nonfinite_steps_skipped": skipped,
        "logged_optimizer_steps_per_epoch": dict(sorted(epoch_counts.items())),
        "gradient_norm": {
            "measured_steps": len(norms),
            "nonfinite_steps": len(norms) - len(finite_norms),
            "max_finite": max(finite_norms, default=None),
            "clip_threshold": threshold,
            "clipped_fraction_of_finite_steps": (
                sum(v > threshold for v in finite_norms) / len(finite_norms)
                if threshold > 0 and finite_norms
                else None
            ),
        },
        **sizes,
        "training_epochs": config["num_train_epochs"],
        "elapsed_process_seconds": seconds,
        "steady_step_seconds": times,
        "mean_steady_step_seconds": mean,
        "hourly_gpu_usd": hourly,
        "process_gpu_cost_usd_at_rate": seconds * hourly / 3600,
        "friday_projection": {
            "contexts": contexts,
            "steps": projected_steps,
            "gpu_usd": projected_steps * mean * hourly / 3600,
            "basis": "same batch layout, epochs, and cost per measured post-warmup optimizer step; excludes eval, loading, storage, CPU and memory",
        },
    }


def _terminal_checkpoint(output):
    states = [p for p in output.glob("checkpoint-*/trainer_state.json") if p.parent.name[11:].isdigit()]
    if not states:
        raise ValueError(f"No published trainer state in {output}")
    last = max(states, key=lambda p: int(p.parent.name[11:]))
    state = json.loads(last.read_text(encoding="utf8"))
    if state["global_step"] != int(last.parent.name[11:]) or state["global_step"] != state["max_steps"]:
        raise ValueError(f"Latest published checkpoint is not the terminal step: {last}")
    return last.parent, state


def _publish_adapter(last, directory, config, receipt):
    adapter = json.loads((last / ADAPTER_FILES[0]).read_text(encoding="utf8"))
    provenance = json.loads((last / ADAPTER_FILES[2]).read_text(encoding="utf8"))
    if (
        adapter["r"] != config["lora_r"]
        or set(adapter["target_modules"]) != set(config["lora_target_modules"])
        or adapter["revision"] != config["model_revision"]
        or provenance.get("gpt_oss_attention_sinks") != "live"
    ):
        raise ValueError(f"Final adapter at {last} has incompatible rank, targets, base revision or sink policy")
    # Offline EP loading can stamp the absolute cache path into PEFT's config.
    # Accept it only when the pinned Hub lookup resolves to the same directory.
    raw_base = adapter["base_model_name_or_path"]
    model_id = config["model_name_or_path"]
    if raw_base != model_id:
        cached = snapshot_download(repo_id=model_id, revision=adapter["revision"], local_files_only=True)
        if not isinstance(raw_base, str) or not Path(raw_base).is_absolute() or not Path(raw_base).samefile(cached):
            raise ValueError(f"Checkpoint base does not match the pinned snapshot of {model_id}")
    with safe_open(last / ADAPTER_FILES[1], framework="numpy") as tensors:
        keys = set(tensors.keys())
        lows = {name.removesuffix(".lora_A.weight") for name in keys if name.endswith(".lora_A.weight")}
        highs = {name.removesuffix(".lora_B.weight") for name in keys if name.endswith(".lora_B.weight")}
        if lows != highs or {name.rsplit(".", 1)[-1] for name in lows} != set(config["lora_target_modules"]):
            raise ValueError(f"Unpaired or missing LoRA targets in {last}")
        for name in lows:
            if (
                tensors.get_slice(name + ".lora_A.weight").get_shape()[0] != adapter["r"]
                or tensors.get_slice(name + ".lora_B.weight").get_shape()[1] != adapter["r"]
            ):
                raise ValueError(f"LoRA tensor rank differs from its config: {name}")
    with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
        stage = Path(staging) / "ready"
        stage.mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(last / name, stage / name)
        if raw_base != model_id:
            _write_json(stage / ADAPTER_FILES[0], {**adapter, "base_model_name_or_path": model_id})
        receipt["checkpoint_config_sha256"] = _digest(last / ADAPTER_FILES[0])
        receipt["checkpoint_base_model_name_or_path"] = raw_base
        receipt["adapter_sha256"] = {name: _digest(stage / name) for name in ADAPTER_FILES}
        _write_json(stage / "smoke-receipt.json", receipt)
        stage.rename(directory)


def _train(arm, run, config_path, args):
    arm_dir = run / arm
    arm_dir.mkdir(exist_ok=True)
    adapter_dir = arm_dir / "adapter"
    config_hash = _digest(config_path)
    if adapter_dir.exists():
        receipt = json.loads((adapter_dir / "smoke-receipt.json").read_text(encoding="utf8"))
        if (
            receipt["config_sha256"] != config_hash
            or receipt["source_commit"] != os.environ["HALO_SOURCE_COMMIT"]
            or receipt["adapter_sha256"] != {name: _digest(adapter_dir / name) for name in ADAPTER_FILES}
        ):
            raise ValueError(f"Existing adapter or training configuration differs for {arm}")
        return receipt
    attempts = sorted(arm_dir.glob("attempt-*"), key=lambda p: int(p.name[8:]))
    finished = [d for d in attempts if (d / "process-complete.json").is_file()]
    attempt = finished[-1] if finished else arm_dir / f"attempt-{len(attempts) + 1}"
    output = attempt / "checkpoints"
    config_copy = attempt / "config.yaml"
    command = _command(arm, config_copy, output)
    logfile = attempt / "training.log"
    completion = attempt / "process-complete.json"
    if finished:
        previous = json.loads(completion.read_text(encoding="utf8"))
        if previous["source_commit"] != os.environ["HALO_SOURCE_COMMIT"] or _digest(config_copy) != config_hash:
            raise ValueError(f"Previous run differs from the requested runtime or config: {attempt}")
        seconds = previous["seconds"]
    else:
        attempt.mkdir()
        shutil.copyfile(config_path, config_copy)
        _run_logged([*command, "--dry_run"], attempt / "dry-run.log")
        start = time.monotonic()
        _run_logged(command, logfile)
        seconds = time.monotonic() - start
        _write_json(completion, {"source_commit": os.environ["HALO_SOURCE_COMMIT"], "seconds": seconds})
    config = yaml.safe_load(config_copy.read_text(encoding="utf8"))
    last, state = _terminal_checkpoint(output)
    receipt = {
        "arm": arm,
        "seed": config["seed"],
        "config": str(config_copy),
        "config_sha256": config_hash,
        "source_commit": os.environ["HALO_SOURCE_COMMIT"],
        "command": command,
        "log": str(logfile),
        "checkpoint": str(last),
        "adapter": str(adapter_dir),
        "measurement": _measurement(logfile, state, config, seconds, args.node_hourly_usd, args.friday_contexts),
    }
    _publish_adapter(last, adapter_dir, config, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpu", choices=("B200", "H200"), default="B200")
    parser.add_argument("--node-hourly-usd", type=float, help="Hourly price of the eight GPUs combined")
    parser.add_argument("--friday-contexts", type=int, default=12000)
    parser.add_argument("--image-id", help="Provider ID for the training image")
    parser.add_argument("--dry-run", action="store_true", help="Print commands locally without accessing a GPU")
    args = parser.parse_args()
    if args.node_hourly_usd is None:
        args.node_hourly_usd = 8 * 4.99 if args.gpu == "H200" else 59.92
    if not (0 < args.node_hourly_usd < math.inf and args.friday_contexts > 0):
        parser.error("Provide a positive finite hourly rate and a positive projected context count")
    config_dir = Path("/opt/halo-smoke-hopper") if args.gpu == "H200" else ROOT / "competition/verification/smoke"
    configs = {arm: config_dir / f"{arm}.yaml" for arm in ARMS}
    if args.dry_run:
        for arm, config in configs.items():
            command = _command(arm, config, args.run_dir / arm / "attempt-1/checkpoints")
            sys.stdout.write(shlex.join(["python", *command[1:]]) + "\n")
        return
    run = args.run_dir.absolute()
    if args.gpu != os.environ.get("SMOKE_COMPUTE", "B200"):
        raise RuntimeError("The requested GPU family disagrees with the built training image")
    hardware = _preflight(run, args.gpu)
    run.mkdir(parents=True, exist_ok=True)
    evidence = {
        "start_utc": datetime.now(UTC).isoformat(),
        "image_id": args.image_id,
        "preflight": hardware,
        "arms": {},
    }
    _write_json(run / "training.json", evidence)
    _run_logged(
        [sys.executable, "-m", "competition.verification.smoke.data", "--output", str(VOLUME / "smoke/data")],
        run / f"data-{time.time_ns()}.log",
    )
    for arm, config in configs.items():
        try:
            evidence["arms"][arm] = _train(arm, run, config, args)
        except Exception as exc:
            evidence["failed_arm"] = arm
            evidence["error"] = str(exc)
            raise
        finally:
            _write_json(run / "training.json", evidence)


if __name__ == "__main__":
    main()
