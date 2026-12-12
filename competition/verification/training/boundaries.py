"""Request the two extra Halo checkpoint saves and retain them before training proceeds."""

import math
from pathlib import Path

from transformers.trainer_callback import TrainerCallback

from competition.verification.training.checkpoints import MILESTONES, reconcile, retain, step_for, verification


class AdapterBoundaries(TrainerCallback):
    def __init__(self, cfg, identity, rank_zero):
        self.cfg = cfg
        self.identity = identity
        self.checkpoints = Path(cfg["output_dir"])
        self.retained = self.checkpoints.parent / "retained"
        self.rank_zero = rank_zero

    def on_train_begin(self, args, state, control, **kwargs):
        self.rank_zero(
            lambda: reconcile(
                self.checkpoints, self.retained, self.cfg, self.identity, state.global_step, state.max_steps
            )
        )

    def on_step_end(self, args, state, control, **kwargs):
        for epoch in MILESTONES.values():
            if state.global_step == step_for(epoch, state.max_steps):
                if not math.isclose(state.epoch, epoch, rel_tol=0, abs_tol=1e-8):
                    raise ValueError("Trainer epoch and scheduled boundary disagree")
                control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        for name, epoch in MILESTONES.items():
            if state.global_step == step_for(epoch, state.max_steps):
                source = self.checkpoints / f"checkpoint-{state.global_step}"
                self.rank_zero(
                    lambda name=name, source=source: retain(
                        source, self.retained / name, name, self.cfg, self.identity
                    )
                )

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step != state.max_steps:
            raise ValueError("Trainer stopped before the frozen two-epoch schedule completed")
        self.rank_zero(lambda: verification(self.retained, self.identity))
