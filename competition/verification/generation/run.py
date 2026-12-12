"""Generate or rejoin a split shard. Run with python -m competition.verification.generation.run."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from filelock import FileLock

from .journal import Journal, replace_rows
from .model import Answerer, digest, settings
from .runner import BranchRunner, CallLimit, paired_records, read_by_id, select_rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    grading = parser.add_mutually_exclusive_group(required=True)
    grading.add_argument("--gold", type=Path)
    grading.add_argument("--defer-grading", action="store_true", help="Record raw branch events using questions alone")
    parser.add_argument("--split", required=True, choices=("panel", "additional_train", "dev", "test", "transfer"))
    parser.add_argument("--output", type=Path, required=True, help="Private durable root outside the checkout")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--per-family", type=int, help="Seed-select this many per family before sharding")
    parser.add_argument("--repeat-ids", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--actions", nargs="+", choices=("ANSWER", "CHECK", "SEARCH", "ABSTAIN"), default=["ANSWER", "CHECK"]
    )
    parser.add_argument("--deployment", type=Path, help="Provider-recorded JSON with image and launch_line")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--corpus-revision", help="Immutable private artifact commit used to download --index")
    parser.add_argument("--materialize-only", action="store_true", help="Rejoin recorded outcomes without an endpoint")
    parser.add_argument("--max-new-calls", type=int, help="Return after this many new physical generation calls")
    args = parser.parse_args()
    if args.defer_grading and args.materialize_only:
        parser.error("Rejoining graded records requires --gold")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("expected 0 <= --shard-index < --shard-count")
    if min(args.repeat_ids) < 0 or len(set(args.repeat_ids)) != len(args.repeat_ids):
        parser.error("repeat IDs must be distinct nonnegative integers")
    if (args.per_family is not None and args.per_family < 1) or (
        args.max_new_calls is not None and args.max_new_calls < 0
    ):
        parser.error("invalid selection or call limit")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("store pilot artifacts outside the checkout")
    if not args.materialize_only and not args.deployment:
        parser.error("generation requires --deployment")
    if (
        not args.materialize_only
        and "SEARCH" in args.actions
        and (not args.index or not re.fullmatch("[0-9a-f]{40}", args.corpus_revision or ""))
    ):
        parser.error("SEARCH requires --index and its immutable --corpus-revision")
    return args


def record_metadata(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"{path.name} differs on resume; use the original inputs or another output root")
    else:
        replace_rows(path, [value])


def run(args):
    deferred = getattr(args, "defer_grading", False)
    inputs = read_by_id(args.questions)
    if deferred and (
        args.gold is not None
        or args.materialize_only
        or any(set(q) != {"question_id", "question", "family", "split"} for q in inputs.values())
    ):
        raise ValueError("Deferred grading requires question-only input and produces a raw journal")
    questions = list(select_rows(inputs, args.split, args.seed, args.per_family, args.shard_index, args.shard_count))
    gold = None if deferred else read_by_id(args.gold)
    if gold is not None and any(q["question_id"] not in gold for q in questions):
        raise ValueError("missing grader sidecar entry")
    shard_id = f"{args.shard_index:05d}-of-{args.shard_count:05d}"
    config = settings()
    revision = digest(config)
    output = args.output / "ungraded" if deferred else args.output
    directory = output / args.split / f"seed-{args.seed}" / revision / shard_id
    if args.materialize_only and not (directory / "meta.json").is_file():
        raise FileNotFoundError("no journal metadata for the requested shard")
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / "writer.lock", timeout=0):
        metadata = {
            "schema_version": 1,
            "settings_revision": revision,
            "settings": config,
            "seed": args.seed,
            "split": args.split,
            "shard_id": shard_id,
            "per_family": args.per_family,
            "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
            "gold_sha256": None if deferred else hashlib.sha256(args.gold.read_bytes()).hexdigest(),
            "selected_ids_sha256": digest([q["question_id"] for q in questions]),
        }
        record_metadata(directory / "meta.json", metadata)
        log = Journal(directory / "events.jsonl")
        stop = "finished"
        if not args.materialize_only and questions:
            answerer = Answerer(os.environ["VLLM_SERVER_URL"], json.loads(args.deployment.read_bytes()))
            deployment_id = digest(answerer.provenance)
            record_metadata(directory / f"deployment-{deployment_id}.json", answerer.provenance)
            index = render = None
            if "SEARCH" in args.actions:
                from competition.verification.data.retrieval import PassageIndex, render_evidence  # noqa: PLC0415

                record_metadata(directory / "corpus.json", {"revision": args.corpus_revision})
                index = PassageIndex.load(args.index)
                render = render_evidence
            runner = BranchRunner(log, answerer, args.seed, args.max_new_calls, index, render, args.corpus_revision)
            try:
                runner.run(questions, set(args.actions), args.repeat_ids)
            except CallLimit:
                stop = "call_limit"
        physical = Counter(k.rsplit("/", 1)[1] for k in log.results)
        if deferred:
            return {
                "stop": stop,
                "questions": len(questions),
                "grading": "deferred",
                "physical_finished": physical,
                "journal": str(log.path),
                "unresolved_attempts": sum(log.attempts.values()) - len(log.results),
            }
        # Each repeat range has a separate view so adding a repeat never overwrites a previous one.
        view = directory / ("paired-r" + "-".join(map(str, sorted(args.repeat_ids))) + ".jsonl")
        replace_rows(view, paired_records(questions, gold, log, sorted(args.repeat_ids), metadata))
        summary = {
            "stop": stop,
            "questions": len(questions),
            "contexts": len(questions) * 2 * len(args.repeat_ids),
            "physical_finished": physical,
            "unresolved_attempts": sum(log.attempts.values()) - len(log.results),
            "paired_path": str(view),
        }
        return summary


if __name__ == "__main__":
    sys.stdout.write(json.dumps(run(arguments())) + "\n")
