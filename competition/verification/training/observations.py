"""Rank-zero observations of the real optimizer inputs, updates and checkpoint writes."""

import json
import math
import time
from functools import wraps
from pathlib import Path
from unittest.mock import patch

from transformers import TrainerCallback

from competition.verification.generation.model import load_tokenizer
from eval.policy import ACTIONS, completion_ids


def _first_batch(batch, arm, cfg, root):
    if arm == "sft":
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        # A padding-free collator can omit the attention mask when this one row needs no padding.
        mask = batch["attention_mask"][0].tolist() if "attention_mask" in batch else [1] * len(ids)
        active = [(i, y) for i, y, keep in zip(ids, labels, mask, strict=True) if keep]
        ids, labels = map(list, zip(*active, strict=True))
        with (root / "configs/sft-tokens.jsonl").open(encoding="utf8") as rows:
            for index, line in enumerate(rows):
                row = json.loads(line)
                if row["input_ids"] == ids and row["labels"] == labels:
                    matched_row = index
                    break
            else:
                raise ValueError("First SFT batch tokens or label mask differ from the verified native inputs")
        count = sum(y != -100 for y in labels)
        if count == 0 or labels != [-100] * (len(ids) - count) + ids[-count:]:
            raise ValueError("First SFT batch lost its completion-only supervision")
        return {"source_training_row": matched_row, "row_tokens": len(ids), "supervised_tokens": count}

    from halo.trainers.grpo.objective.advantages import compute_group_advantages  # noqa: PLC0415

    group = int(batch["group_id"][0])
    if int(batch["group_size"][0]) != len(ACTIONS) or group < 0:
        raise ValueError("Expected a four-action training group in the first offline GRPO batch")
    with Path(cfg["dataset"][0]).open(encoding="utf8") as rows:
        row = next(json.loads(line) for i, line in enumerate(rows) if i == group)
    if [c[0]["content"] for c in row["completions"]] != list(ACTIONS) or len(row["rewards"]) != len(ACTIONS):
        raise ValueError("First GRPO training group differs from the frozen action order")
    prefix, suffix = completion_ids(load_tokenizer(), row["prompt"])
    actual_prompt = batch["prompt_input_ids"][0][batch["prompt_attention_mask"][0].bool()].tolist()
    actual_tail = batch["completion_input_ids"][0][batch["completion_attention_mask"][0].bool()].tolist()
    action = next((key for key, value in suffix.items() if value == actual_tail), None)
    if action is None or prefix != actual_prompt:
        raise ValueError("First actual GRPO batch differs from its source group or deployed token boundary")
    expected = compute_group_advantages(row["rewards"], arm, cfg["best_completion_emphasis"])[ACTIONS.index(action)]
    observed = float(batch["advantage"][0])
    if not math.isclose(observed, expected, rel_tol=1e-6, abs_tol=1e-7):
        raise ValueError("First actual GRPO advantage disagrees with its source reward and registered method")
    return {
        "source_training_row": group,
        "prompt_tokens": len(prefix),
        "completion_tokens": len(actual_tail),
        "action": action,
        "action_order": list(ACTIONS),
        "rewards": row["rewards"],
        "advantage": observed,
    }


def _model_evidence(model):
    from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks  # noqa: PLC0415

    targets = set()
    sinks = []
    count = 0
    for name, weight in model.named_parameters():
        parts = name.split(".")
        for side, axis in (("lora_A", 0), ("lora_B", 1)):
            if side in parts:
                if weight.shape[axis] != 32 or not weight.requires_grad:
                    raise ValueError(f"Unexpected LoRA rank or frozen adapter parameter at {name}")
                targets.add((parts[parts.index(side) - 1], side))
                count += 1
        if name.endswith(".sinks"):
            sinks.append(weight)
    expected = {(target, side) for target in ("q_proj", "v_proj") for side in ("lora_A", "lora_B")}
    if targets != expected or not sinks or not has_live_attention_sinks(model):
        raise ValueError(f"Expected live attention sinks and rank-32 q/v LoRA on the training model, got {targets}")
    # Reading one rank-local slice avoids an extra collective on FSDP-sharded frozen parameters.
    values = sinks[0].detach()
    if hasattr(values, "to_local"):
        values = values.to_local()
    samples = values.flatten()[:64].float().cpu().tolist()
    if samples and not any(math.isfinite(value) and value > -1e30 for value in samples):
        raise ValueError("First loaded attention sink slice contains only neutralized or invalid values")
    return {
        "rank": 32,
        "targets": sorted(targets),
        "lora_parameter_tensors": count,
        "sink_parameter_tensors": len(sinks),
        "sink_sample_values": samples,
        "live_sink_policy": True,
    }


def _safe_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


class TrainingObservations(TrainerCallback):
    def __init__(self, directory, arm, cfg):
        self.directory = directory
        self.arm = arm
        self.cfg = cfg
        self.file = directory / f"observations-{time.time_ns()}.jsonl"
        self.step_end = None
        self.observed_first = False

    def emit(self, event, **values):
        record = {"event": event, "unix_time": time.time(), **{key: _safe_value(v) for key, v in values.items()}}
        with self.file.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, allow_nan=False, default=str) + "\n")

    def observe_first_input(self, trainer_class):
        original = trainer_class.training_step

        @wraps(original)
        def training_step(trainer, model, inputs, *args, **kwargs):
            if not self.observed_first:
                self.observed_first = True
                batch = _first_batch(inputs, self.arm, self.cfg, self.directory.parent)
                evidence = _model_evidence(trainer.model)
                effective_batch = trainer.args.per_device_train_batch_size * trainer.args.world_size
                self.emit(
                    "first_batch",
                    batch=batch,
                    model=evidence,
                    learning_rate=trainer.args.learning_rate,
                    effective_batch=effective_batch * trainer.args.gradient_accumulation_steps,
                    max_steps=trainer.state.max_steps,
                    resumed_at=trainer.state.global_step,
                )
            return original(trainer, model, inputs, *args, **kwargs)

        return patch.object(trainer_class, "training_step", training_step)

    def on_step_end(self, args, state, control, **kwargs):
        self.step_end = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.emit("metrics", **{**(logs or {}), "step": state.global_step, "max_steps": state.max_steps})

    def on_save(self, args, state, control, **kwargs):
        duration = time.monotonic() - self.step_end if self.step_end is not None else None
        self.emit("checkpoint", step=state.global_step, epoch=state.epoch, seconds_since_step_end=duration)
