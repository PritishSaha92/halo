"""Restore source-linked TriviaQA rows from the pinned upstream rc.wikipedia snapshot.

This only reconstructs the training and evaluation rows. Retrieval and model assets
are separate. The release inventory is the authority on every reconstructed byte.
"""

import argparse
import hashlib
import json
from pathlib import Path

from competition.verification.data.sources import parquet_rows, write_jsonl
from eval.policy import policy_messages


def factual_records(folder):
    files = sorted(folder.glob("*.parquet"))
    if len(files) != 9:
        raise ValueError("Expected the nine pinned rc.wikipedia shards")
    by_id = {}
    for path in files:
        for item in parquet_rows(path, ["question_id", "question", "answer", "entity_pages.title"]):
            key = "trivia:" + item["question_id"]
            if key in by_id:
                raise ValueError("Repeated TriviaQA ID")
            by_id[key] = item
    return by_id


def restore(record, kind, source):
    if "upstream_id" not in record:
        return record
    qid = record["upstream_id"]
    item = source[qid]
    if kind == "questions":
        return {"family": "factual", "question_id": qid, "question": item["question"], "split": "test"}
    if kind == "gold":
        answer = item["answer"]
        return {
            "question_id": qid,
            "answer": answer["value"],
            "aliases": answer.get("aliases") or [],
            "evidence_titles": item["entity_pages"]["title"],
        }
    prompt = policy_messages(item["question"], record["candidate"], record["confidence"])
    if kind == "sft":
        prompt.append(record["target"])
        return {"prompt": prompt, "reasoning_effort": "low"}
    if kind == "grpo":
        return {
            "prompt": prompt,
            "reasoning_effort": "low",
            "completions": record["completions"],
            "rewards": record["rewards"],
        }
    raise ValueError("Unexpected upstream reference")


def rebuild(package, snapshot, dest):
    inventory = json.loads(Path(__file__).with_name("package-sha256.json").read_bytes())
    source = factual_records(snapshot)
    dest.mkdir(parents=True, exist_ok=False)
    for kind in ["questions", "gold", "manifest", "audit", "sft", "grpo"]:
        training = kind not in {"questions", "gold"}
        relative = Path("export" if training else "test") / (kind + (".json" if kind == "manifest" else ".jsonl"))
        target = dest / relative
        target.parent.mkdir(exist_ok=True)
        if kind in {"audit", "manifest"}:
            target.write_bytes((package / relative).read_bytes())
        else:
            with (package / relative).open(encoding="utf-8") as records:
                rows = (restore(json.loads(line), kind, source) for line in records)
                if training:
                    with target.open("w", encoding="utf-8", newline="\n") as output:
                        for row in rows:
                            output.write(
                                json.dumps(
                                    row, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                                )
                                + "\n"
                            )
                else:
                    write_jsonl(target, rows)
        entry = inventory["training"][target.name] if training else inventory["evaluation"][relative.as_posix()]
        if hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Reconstruction hash mismatch for {relative}. Discard the partial output.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.package, args.snapshot, args.output)
