"""Run the normal Halo 1.3.1 trainer with a process-local adapter retention callback."""

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from transformers.trainer import DEFAULT_CALLBACKS

from competition.verification.training.boundaries import AdapterBoundaries
from competition.verification.training.launch import require_halo_runtime, write_once
from competition.verification.training.observations import TrainingObservations
from competition.verification.training.prepare import ROOT, sha
from halo.entrypoints.script import with_distributed_teardown
from halo.runtime.consensus import run_on_rank0_raising_everywhere
from halo.trainers.grpo.objective import advantages
from scripts.training import sft
from scripts.training.grpo import offline


def main():
    config, identity_file = map(Path, sys.argv[1:])
    cfg = yaml.safe_load(config.read_bytes())
    identity = json.loads(identity_file.read_bytes())
    halo_version = require_halo_runtime()
    if (
        int(os.environ["WORLD_SIZE"]) != 8
        or int(os.environ["LOCAL_WORLD_SIZE"]) != 8
        or torch.cuda.device_count() != 8
        or "B200" not in torch.cuda.get_device_name(int(os.environ["LOCAL_RANK"]))
        or "mean_center" not in advantages.GROUP_ADVANTAGE_METHODS
        or Path(advantages.__file__).resolve() != ROOT / "halo/trainers/grpo/objective/advantages.py"
        or sha(config) != identity["config_sha256"]
    ):
        raise ValueError("Real arms require the registered config, checkout and Halo 1.3.1 on one eight-B200 node")

    if int(os.environ["RANK"]) == 0:
        runtime = {
            "halo": halo_version,
            "torch": str(torch.__version__),
            "advantages_module": str(Path(advantages.__file__).resolve()),
            "registered_advantages": sorted(advantages.GROUP_ADVANTAGE_METHODS),
            "devices": [torch.cuda.get_device_name(i) for i in range(8)],
            "source_commit": identity["source_commit"],
            "config_sha256": sha(config),
        }
        write_once(identity_file.parent / "runtime.json", runtime)
        sys.stdout.write(json.dumps(runtime) + "\n")

    def rank_zero(fn):
        run_on_rank0_raising_everywhere(fn, lambda e: f"Adapter retention failed: {e}")

    cb = AdapterBoundaries(cfg, identity, rank_zero)
    trainer = sft if identity["arm"] == "sft" else offline
    callbacks = [cb]
    observation = nullcontext()
    if int(os.environ["RANK"]) == 0:
        metrics = TrainingObservations(identity_file.parent, identity["arm"], cfg)
        trainer_class = sft.DistributedSFTTrainer if trainer is sft else offline.OfflineGRPOTrainer
        observation = metrics.observe_first_input(trainer_class)
        callbacks.append(metrics)
    DEFAULT_CALLBACKS.extend(callbacks)
    try:
        sys.argv = [str(trainer.__file__), str(config)]
        with observation:
            with_distributed_teardown(trainer.main)()
    finally:
        for callback in callbacks:
            DEFAULT_CALLBACKS.remove(callback)


if __name__ == "__main__":
    main()
