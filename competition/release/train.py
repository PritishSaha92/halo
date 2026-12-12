"""Prepare the full matched export and launch the selected Halo offline GRPO recipe."""

import argparse
import json
import sys
from pathlib import Path

from competition.verification.generation.model import load_tokenizer
from competition.verification.training.launch import launch
from competition.verification.training.prepare import prepare, sha

EXPORT = "14d4ff554624d88af90be2bdb05b12d889091211988f07fa637457d50fc0f535"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--source-commit", help="Full Git revision when mounting a Git archive")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    root = a.run_root.resolve()
    if root.exists():
        p.error("Choose a fresh scratch directory for each independent run")
    inputs = prepare(a.export.resolve(), EXPORT, root, load_tokenizer(), source_commit=a.source_commit)
    if (inputs["questions"], inputs["examples_per_arm"], inputs["forced_abstentions"]) != (6000, 11111, 889):
        raise ValueError("Unexpected training population")
    result = launch(root, "mean_center", 0, sha(root / "configs/inputs.json"), dry_run=a.dry_run)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
