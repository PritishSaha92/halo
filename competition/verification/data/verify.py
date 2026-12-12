"""Verify checksums and query a local copy of the versioned evidence index."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .retrieval import TOKEN_BUDGET, PassageIndex, render_evidence


def verify_files(path):
    manifest = json.loads((path / "corpus/artifact.json").read_text("utf8"))
    files = {
        p.relative_to(path).as_posix()
        for folder in ("corpus", "index")
        for p in (path / folder).rglob("*")
        if p.is_file() and p != path / "corpus/artifact.json"
    }
    if set(manifest["sha256"]) != files:
        raise ValueError("artifact manifest differs from the downloaded file list")
    for name, digest in manifest["sha256"].items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"artifact checksum mismatch for {name}")
    return len(files)


def verify(path, query):
    checked = verify_files(path)
    index = PassageIndex.load(path)
    hits = index.search(query, 5)
    tokens = len(index.tokenizer.encode(render_evidence(hits), add_special_tokens=False).ids)
    if not hits or tokens > TOKEN_BUDGET:
        raise ValueError(f"positive retrieval probe returned {len(hits)} hits and {tokens} tokens")
    return {
        "checked_files": checked,
        "passages": len(index.offsets),
        "reading_tokens": tokens,
        "passage_ids": [p["passage_id"] for p in hits],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--query", default="history of mathematics")
    args = parser.parse_args()
    if bool(args.repo) != bool(args.revision):
        parser.error("--repo and --revision must be supplied together")
    if args.repo:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snapshot_download(
            args.repo,
            repo_type="dataset",
            revision=args.revision,
            local_dir=args.artifact_dir,
            allow_patterns=["corpus/*", "index/*"],
        )
    sys.stdout.write(json.dumps(verify(args.artifact_dir, args.query), indent=2) + "\n")
