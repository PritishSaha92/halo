"""Reconstruct registered question files from the original pinned sources without uploading anything."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "verification/data"
PATTERNS = {
    "trivia": "rc.wikipedia/*.parquet",
    "hotpot": "distractor/*.parquet",
    "math": "*/train*.parquet",
    "math500": "test.jsonl",
    "simpleqa": "simple_qa_test_set.csv",
    "wiki": "20231101.en/*.parquet",
}


def verify(directory, expected):
    for name, pin in expected.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                raise ValueError(f"Reconstructed file differs from registration: {name}")


def main():
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    from competition.verification.data import sources, splits  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--with-index", action="store_true")
    p.add_argument("--offline", action="store_true", help="Use a previously populated source directory")
    a = p.parse_args()
    repo = DATA.parents[2]
    if any(path.resolve().is_relative_to(repo) for path in [a.sources, a.output]):
        p.error("Use scratch outside the checkout")
    if a.output.exists() or a.sources.resolve().is_relative_to(a.output.resolve()):
        p.error("Use a new output directory separate from the sources")
    if not a.offline:
        for key, pattern in PATTERNS.items():
            if key != "wiki" or a.with_index:
                dataset, revision, _ = sources.SOURCES[key]
                snapshot_download(
                    dataset,
                    repo_type="dataset",
                    revision=revision,
                    token=False,
                    allow_patterns=[pattern],
                    local_dir=a.sources / key,
                    max_workers=4,
                )
        if a.with_index:
            hf_hub_download(
                sources.TOKENIZER,
                "tokenizer.json",
                revision=sources.TOKENIZER_REVISION,
                token=False,
                local_dir=a.sources / "tokenizer",
            )
    result = splits.build(a.sources, a.output)
    expected = json.loads((DATA / "split-manifest.json").read_bytes())["sha256"]
    verify(a.output, expected)
    if a.with_index:
        from competition.verification.data import corpus  # noqa: PLC0415

        corpus.build(a.sources, a.output)
        pin = json.loads((DATA / "artifacts.json").read_bytes())["corpus_manifest_sha256"]
        verify(a.output, {"corpus/artifact.json": pin})
        verify(a.output, json.loads((a.output / "corpus/artifact.json").read_bytes())["sha256"])
    sys.stdout.write(json.dumps({"counts": result["counts"], "verified_index": a.with_index}) + "\n")


if __name__ == "__main__":
    main()
