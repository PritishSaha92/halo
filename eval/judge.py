"""Preflight and time one live evaluation against a loopback Halo vLLM server."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

from competition.verification.generation.model import IMAGE, MODEL, REVISION, load_tokenizer
from competition.verification.pilot_worker import ROOT, wait_for_server
from competition.verification.smoke.serve import URL, file_hash, launch_command, serving_gpu
from eval.calibration import GENERATION_SEED, load_artifact
from eval.fresh import LIVE_SPLITS, load_index, question_rows, require_fresh_policy

CLIENT = {
    "transformers": "5.26.0",
    "Jinja2": "3.1.6",
    "bm25s": "0.3.8",
    "math-verify": "0.9.0",
    "pyarrow": "23.0.1",
    "scikit-learn": "1.7.2",
    "scipy": "1.16.3",
    "antlr4-python3-runtime": "4.13.2",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--cohort", choices=LIVE_SPLITS, default="fresh")
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--calibration-sha256", required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--adapter", type=Path, help="Omit for the prompted base, or supply local PEFT directory")
    p.add_argument("--adapter-config-sha256", help="Published SHA-256 of the adapter configuration")
    p.add_argument("--seed", required=True, type=int, help="Frozen policy scoring seed")
    p.add_argument("--generation-seed", type=int, default=GENERATION_SEED)
    p.add_argument("--first-slot", choices=("0", "1", "both"), default="0")
    p.add_argument("--engine-python", required=True, help="System interpreter of the pristine vLLM image")
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    if args.timeout < 1 or bool(args.adapter) != bool(args.adapter_config_sha256):
        p.error("Set a positive timeout and give --adapter and its configuration SHA-256 together")
    if args.questions.resolve() == args.gold.resolve() or not args.gold.is_file():
        p.error("Supply a separate grader key file")
    start = time.monotonic()
    out = args.output_dir.resolve()
    if out.is_relative_to(ROOT):
        p.error("Use an output directory on scratch outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        VLLM_SERVER_URL=URL,
        VLLM_SERVER_DEV_MODE="1",
        WANDB_MODE="disabled",
    )
    actual = {name: version(name) for name in CLIENT}
    if actual != CLIENT:
        raise ValueError(f"Stage the pinned scoring client dependencies before launching: {actual}")
    gpu = serving_gpu()
    patches = sorted(p.stem for p in (ROOT / "docker/vllm/patches").glob("vllm_*_patch.py"))
    if not patches:
        raise ValueError("Missing Halo vLLM patch inventory in the checkout")
    expected = "0.32.0|" + ",".join(patches)
    engine = (
        subprocess.check_output(
            [
                args.engine_python,
                "-c",
                "import sys; from competition.verification.pilot_worker import check_engine_image; print(check_engine_image(sys.argv[1]))",
                expected,
            ],
            cwd=ROOT,
            text=True,
            timeout=60,
        )
        .strip()
        .splitlines()[-1]
    )
    spec = load_artifact(args.calibration, args.calibration_sha256)
    tokenizer = load_tokenizer()
    model, revision = MODEL, REVISION
    if args.adapter:
        adapter = args.adapter.resolve()
        config = adapter / "adapter_config.json"
        if file_hash(config) != args.adapter_config_sha256:
            raise ValueError("Adapter configuration SHA-256 mismatch")
        cfg = json.loads(config.read_bytes())
        if cfg["base_model_name_or_path"] != MODEL or cfg.get("revision") != REVISION:
            raise ValueError("Adapter base or revision differs from the frozen answerer")
        model, revision = spec["policy"]["policy"], file_hash(adapter / "adapter_model.safetensors")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
            raise ValueError("Expected a named policy adapter calibration")
    else:
        adapter = None
    identity = {
        "policy": model,
        "policy_revision": revision,
        "seed": args.seed,
        "rendered_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
    }
    questions = question_rows(args.questions, args.cohort)
    require_fresh_policy(spec, identity, questions)
    template = out / "template.jinja"
    template.write_bytes(tokenizer.chat_template.encode())
    command = launch_command(adapter, None, template, adapter_name=model)
    command.extend(["--served-model-name", MODEL])
    deployment = {"image": IMAGE, "launch_line": shlex.join(command)}
    if adapter:
        deployment["adapters"] = {model: {"path": str(adapter), "revision": revision}}
    deploy = out / "deployment.json"
    deploy.write_text(json.dumps(deployment, indent=2) + "\n", encoding="utf8")
    receipt = {
        "split": args.cohort,
        "questions": len(questions),
        "questions_sha256": file_hash(args.questions),
        "policy": identity,
        "generation_seed": args.generation_seed,
        "first_slot": args.first_slot,
        "gpu": gpu,
        "engine": engine,
        "client_versions": actual,
        "deployment": deployment,
        "calibration_sha256": args.calibration_sha256,
        "adapter_config_sha256": args.adapter_config_sha256,
    }
    if args.preflight_only:
        _, _, receipt["corpus_revision"] = load_index(args.index)
        receipt["mode"] = "preflight only"
    else:
        with (out / "server.log").open("wb") as log:
            server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_for_server(server, timeout_seconds=max(1, args.timeout - (time.monotonic() - start)))
                subprocess.run(
                    [
                        sys.executable,
                        "eval/score.py",
                        "--mode",
                        "fresh",
                        "--live-split",
                        args.cohort,
                        "--model",
                        model,
                        "--seed",
                        str(args.seed),
                        "--generation-seed",
                        str(args.generation_seed),
                        "--first-slot",
                        args.first_slot,
                        "--deployment",
                        str(deploy),
                        "--questions",
                        str(args.questions.resolve()),
                        "--gold",
                        str(args.gold.resolve()),
                        "--index",
                        str(args.index.resolve()),
                        "--offline-hub-cache",
                        HF_HUB_CACHE,
                        "--calibration",
                        str(args.calibration.resolve()),
                        "--calibration-sha256",
                        args.calibration_sha256,
                        "--output",
                        str(out / "score.json"),
                        "--decisions",
                        str(out / "decisions.jsonl"),
                    ],
                    cwd=ROOT,
                    check=True,
                    timeout=max(1, args.timeout - (time.monotonic() - start)),
                )
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        receipt["mode"] = f"{args.cohort} evaluation"
        receipt["score_sha256"] = file_hash(out / "score.json")
        receipt["decisions_sha256"] = file_hash(out / "decisions.jsonl")
    receipt["total_seconds"] = time.monotonic() - start
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
