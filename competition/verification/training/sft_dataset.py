"""Materialize and re-read capped SFT rows through Halo's preprocessed chat dataset interface."""

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import yaml
from datasets import Dataset, DatasetDict
from filelock import FileLock
from huggingface_hub import snapshot_download
from transformers import AutoConfig

from competition.verification.generation.model import MODEL, REVISION, load_tokenizer
from competition.verification.training.launch import plan
from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    load_preprocessed_metadata,
    verify_preprocessed_dataset,
)
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.loading import load_datasets_auto
from halo.data.sources.paths import METADATA_FILE
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.model_preparation import find_generation_config


def stage_rows(root, expected):
    root = root.resolve()
    plan(root, "sft", 0, expected)
    cfg = yaml.safe_load((root / "configs/sft-s0.yaml").read_bytes())
    target = root / "sft-preprocessed"
    token_file = root / "configs/sft-tokens.jsonl"
    if cfg["dataset"] != str(target):
        raise ValueError("This configuration uses the raw conversation data path")
    rows = [json.loads(line) for line in token_file.read_bytes().splitlines()]
    tok = load_tokenizer()
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    model = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    generation = find_generation_config(snapshot)
    eos = resolve_eos_token_ids(tok, model, generation)
    recipe = PreprocessingConfig(
        model_name_or_path=MODEL,
        mode="chat",
        max_length=cfg["max_length"],
        conversation_field=cfg["conversation_field"],
        reasoning_effort_field=cfg["reasoning_effort_field"],
        assistant_message_template=cfg["assistant_message_template"],
        train_on_completions_only=True,
        chat_template=tok.chat_template,
    )
    stamp = PreprocessedDatasetMetadata(
        model_name=MODEL,
        tokenizer_vocab_size=len(tok),
        rendered_chat_template=tok.chat_template,
        eos_token_ids=sorted(eos),
        final_turn_closer_ids=resolve_final_turn_closers(tok, eos, template_owner=tok),
        max_length=cfg["max_length"],
        train_on_completions_only=True,
        total_train_examples=len(rows),
        config=asdict(recipe),
    )

    def verify(directory):
        loaded, baked = load_datasets_auto(str(directory), test_size=None, dataset_ratio=None)
        verify_preprocessed_dataset(
            load_preprocessed_metadata(str(directory)),
            cfg["max_length"],
            required_model=MODEL,
            required_train_on_completions_only=True,
            render_args=SimpleNamespace(**cfg),
            required_packing=False,
            run_processing_class=tok,
            required_eos_token_ids=eos,
        )
        if (
            not baked
            or len(loaded["train"]) != len(rows)
            or any(a != b for a, b in zip(loaded["train"], rows, strict=True))
        ):
            raise ValueError("Halo's preprocessed reader changed the capped token IDs or final-channel loss masks")

    with FileLock(str(root / "sft-preprocessed.lock")):
        if target.exists():
            verify(target)
        else:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "dataset"
                DatasetDict({"train": Dataset.from_list(rows)}).save_to_disk(str(stage))
                write_stamped_sidecar(str(stage / METADATA_FILE), stamp)
                verify(stage)
                stage.rename(target)
    return {"examples": len(rows), "inputs_sha256": expected, "directory": str(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(stage_rows(args.run_root, args.inputs_sha256)) + "\n")
