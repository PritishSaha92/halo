"""Run the 15-question pilot and base scorer beside a loopback Halo vLLM server."""

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from competition.verification.generation.model import IMAGE, MODEL, REVISION

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def run_client(python, arguments):
    subprocess.run([python, *arguments], cwd=ROOT, check=True)


def generate(python, arguments, output, checkpoint):
    """Publish completed journal lines while the model worker is still running."""
    with subprocess.Popen([python, *arguments], cwd=ROOT) as worker:
        previous = 0
        while worker.poll() is None:
            journal = next(output.rglob("events.jsonl"), None)
            if journal:
                data = journal.read_bytes()
                data = data[: data.rfind(b"\n") + 1]
                if len(data) > previous:
                    events = [json.loads(line) for line in data.splitlines()]
                    completed = [e for e in events if e["phase"] == "finished"]
                    logger.info(
                        "Physical outcomes saved: %d, latest stage: %s",
                        len(completed),
                        completed[-1]["branch_id"].rsplit("/", 1)[-1] if completed else "starting",
                    )
                    checkpoint.mkdir(parents=True, exist_ok=True)
                    (checkpoint / "events.jsonl").write_bytes(data)
                    previous = len(data)
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                continue
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode, worker.args)


def persist(source, destination):
    # Each stage has a unique bucket prefix. Fsync/atomic journal writes stay on local disk.
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl"}:
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def wait_for_server(server, timeout_seconds=1800):
    started = time.monotonic()
    heartbeat = 0
    while time.monotonic() - started < timeout_seconds:
        elapsed = int(time.monotonic() - started)
        if elapsed >= heartbeat:
            logger.info("Waiting for vLLM health, elapsed %ds", elapsed)
            heartbeat = elapsed + 45
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(4)
    raise TimeoutError(f"vLLM did not become ready in {timeout_seconds:.0f} seconds")


def pilot(args, scratch, python, deployment):
    data = args.artifacts
    output = scratch / "run"
    output.mkdir()
    common = [
        "-m",
        "competition.verification.generation.run",
        "--questions",
        str(data / "questions/panel.jsonl"),
        "--gold",
        str(data / "gold/panel.jsonl"),
        "--split",
        "panel",
        "--seed",
        "20261210",
        "--per-family",
        "5",
        "--output",
        str(output),
        "--deployment",
        str(deployment),
    ]
    try:
        # Use the runner's interruption boundary, then start a fresh process on the same files.
        run_client(python, [*common, "--actions", "ANSWER", "CHECK", "--max-new-calls", "2"])
        journal = next(output.rglob("events.jsonl"))
        prefix = journal.read_bytes()
        persist(output, args.output / "interrupted")
        generate(python, [*common, "--actions", "ANSWER", "CHECK"], output, args.output / "progress")
        if not journal.read_bytes().startswith(prefix):
            raise RuntimeError("The restart rewrote the durable prefix")
        paired = next(output.rglob("paired-r0.jsonl"))
        report = ["eval/panel_report.py", "--records", str(paired)]
        run_client(python, [*report, "--output", str(output / "partial-report.json")])
        persist(output, args.output / "answer-check")
        generate(
            python,
            [*common, "--actions", "SEARCH", "--corpus-revision", args.corpus_revision, "--index", str(data)],
            output,
            args.output / "progress",
        )
        run_client(python, [*report, "--output", str(output / "panel-report.json")])
        persist(output, args.output / "paired")
        run_client(
            python,
            [
                "eval/score.py",
                "--mode",
                "panel-diagnostic",
                "--model",
                MODEL,
                "--seed",
                "20261210",
                "--records",
                str(paired),
                "--deployment",
                str(deployment),
                "--output",
                str(output / "base-score.json"),
                "--decisions",
                str(output / "base-decisions.jsonl"),
            ],
        )
    finally:
        persist(output, args.output / "final")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="Immutable private dataset mount")
    parser.add_argument("--corpus-revision", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Unique path on a private writable bucket")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output prefix")
    args.output.mkdir(parents=True)
    scratch = Path("/tmp/halo-15-pilot")
    scratch.mkdir()
    serve_client(scratch, args.output, lambda python, deployment: pilot(args, scratch, python, deployment))


def check_engine_image(expected_identity=None):
    # The image uses sitecustomize on its inherited PYTHONPATH to register six release patches.
    from vllm import envs  # noqa: PLC0415

    registered = envs.environment_variables.get("VLLM_HALO_PATCHES")
    identity = registered() if registered else ""
    if not identity.startswith("0.32.0|") or (expected_identity is not None and identity != expected_identity):
        raise RuntimeError(f"Halo vLLM image patch identity mismatch: {identity!r}; preserve the image PYTHONPATH")
    return identity


def serve_client(scratch, output, client, expected_identity=None):
    identity = check_engine_image(expected_identity)
    (output / "engine-preflight.json").write_text(json.dumps({"engine_identity": identity}) + "\n", encoding="utf8")
    if shutil.disk_usage(scratch).free < 65 * 1024**3:
        raise RuntimeError("The pilot needs 65 GiB of local scratch")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=True)
    logging.basicConfig(level=logging.INFO)
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    serve = [
        "vllm",
        "serve",
        MODEL,
        "--revision",
        REVISION,
        "--tokenizer-revision",
        REVISION,
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--moe-backend",
        "triton",
        "--generation-config",
        "vllm",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--max-model-len",
        "8192",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    deployment = scratch / "deployment.json"
    deployment.write_text(json.dumps({"image": IMAGE, "launch_line": shlex.join(serve)}) + "\n", encoding="utf8")
    shutil.copyfile(deployment, output / deployment.name)
    # Server output can contain request data. Only an allowlisted startup diagnostic is logged on failure.
    with (
        (scratch / "server.log").open("wb") as logfile,
        subprocess.Popen(
            serve,
            stdout=logfile,
            stderr=subprocess.STDOUT,
        ) as server,
    ):
        try:
            python = scratch / "client/bin/python"
            if shutil.which("uv"):
                subprocess.run(
                    ["uv", "venv", "--python", sys.executable, "--seed", str(python.parents[1])], check=True
                )
            else:
                subprocess.run([sys.executable, "-m", "venv", str(python.parents[1])], check=True)
            run_client(
                python,
                [
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "-r",
                    "competition/verification/generation/requirements.txt",
                    "bm25s==0.3.8",
                    "pyarrow==23.0.1",
                    "scikit-learn==1.7.2",
                    "scipy==1.16.3",
                ],
            )
            wait_for_server(server)
            os.environ["VLLM_SERVER_URL"] = "http://127.0.0.1:8000"
            client(python, deployment)
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            if server.poll() not in (None, 0):
                logfile.flush()
                for line in (scratch / "server.log").read_text(errors="replace").splitlines()[-40:]:
                    if any(word in line.lower() for word in ("error", "unrecognized", "memory", "fatal")):
                        logger.error("%s", line[:400])


if __name__ == "__main__":
    main()
