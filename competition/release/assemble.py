"""Assemble four staged snapshots into the exact serving and training trees."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def locations(group, name):
    if group == "training":
        return Path("training/export") / name, Path("export") / name
    path = Path(name)
    folder = {"adapter": "model", "retrieval": "corpus"}.get(path.parts[0])
    return (Path(folder, *path.parts[1:]) if folder else Path("evaluation") / path), path


def assemble(snapshots, output, inventory):
    if output.exists():
        raise FileExistsError("Choose a new scratch directory")
    plan = []
    for group in ("training", "evaluation"):
        for name, entry in inventory[group].items():
            src, dest = locations(group, name)
            if any(p.is_absolute() or ".." in p.parts for p in (src, dest)):
                raise ValueError("Unsafe inventory path")
            source = snapshots / src
            if source.stat().st_size != entry["bytes"]:
                raise ValueError(f"Unexpected size for {src}")
            plan.append((source, dest, entry["sha256"]))
    # A partial build must never appear under the requested output path.
    scratch = output.with_name(output.name + ".partial")
    scratch.mkdir(parents=True, exist_ok=False)
    for source, dest, digest in plan:
        target = scratch / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
        with target.open("rb") as reader:
            if hashlib.file_digest(reader, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {dest}")
    scratch.rename(output)
    return len(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("package-sha256.json").read_bytes())
    assemble(args.snapshots, args.output, manifest)
