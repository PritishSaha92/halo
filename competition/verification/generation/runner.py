"""Execute independent answer branches and join each shared search to both first answers."""

import hashlib
import json
import time
from functools import cache

from .grading import grade
from .journal import blank_outcome, joined_search
from .model import digest
from .prompts import messages


def read_by_id(path):
    rows = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["question_id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"invalid or duplicate question_id {key!r} in {path}")
            rows[key] = row
    return rows


def select_rows(rows, split, seed, per_family, shard_index, shard_count):
    selected = [q for q in rows.values() if q["split"] == split]
    if not selected:
        raise ValueError(f"no questions in split {split}")
    ordered = sorted(selected, key=lambda q: digest([seed, "pilot", q["question_id"]]))
    counts = {}
    for q in ordered:
        family = q["family"]
        if per_family and counts.get(family, 0) >= per_family:
            continue
        counts[family] = counts.get(family, 0) + 1
        partition = int(hashlib.sha256(q["question_id"].encode()).hexdigest(), 16) % shard_count
        if partition == shard_index:
            yield q


def call_seed(seed, key):
    return int(digest([seed, key])[:8], 16) & 0x7FFFFFFF


class CallLimit(Exception):
    """The requested interruption point was reached."""


class BranchRunner:
    def __init__(
        self, journal, answerer, seed, max_new_calls=None, index=None, render_evidence=None, corpus_revision=None
    ):
        self.log = journal
        self.answerer = answerer
        self.seed = seed
        self.max_new_calls = max_new_calls
        self.new_calls = 0
        self.index = index
        self.render_evidence = render_evidence
        self.corpus_revision = corpus_revision

    def run(self, questions, actions, repeats):
        for q in questions:
            qid = q["question_id"]
            for slot in range(2):
                ctx = f"{qid}/a{slot}"
                if "ANSWER" in actions:
                    self.generate(ctx + "/FIRST", "FIRST", q["question"])
                if "CHECK" in actions:
                    first = self.log.results.get(ctx + "/FIRST")
                    if first is None:
                        raise ValueError("CHECK requires ANSWER in this invocation or the shard log")
                    if first["status"] == "ok":
                        for repeat in repeats:
                            self.generate(f"{ctx}/r{repeat}/CHECK", "CHECK", q["question"], proposed=first["answer"])
            if "SEARCH" in actions:
                for repeat in repeats:
                    self.search(f"{qid}/r{repeat}/SEARCH", q["question"])

    def generate(self, key, stage, question, **context):
        if key in self.log.results:
            return self.log.results[key]
        if self.max_new_calls is not None and self.new_calls >= self.max_new_calls:
            raise CallLimit
        conversation = messages(stage, question, **context)
        seed = call_seed(self.seed, key)
        self.new_calls += 1

        def generate():
            record = self.answerer.generate(stage, conversation, seed)
            record["deployment_id"] = digest(self.answerer.provenance)
            return record

        return self._record(key, generate, seed=seed, deployment_id=digest(self.answerer.provenance))

    def _record(self, key, execute, **provenance):
        attempt = self.log.attempts.get(key, 0) + 1
        event = {"schema_version": 1, "branch_id": key, "attempt": attempt, **provenance}
        self.log.append({**event, "phase": "started"})
        outcome = execute()
        self.log.append({**event, "phase": "finished", "outcome": outcome})
        return outcome

    def search(self, key, question):
        query = self.generate(key + "/QUERY", "QUERY", question)
        if query["status"] != "ok":
            return
        retrieval_key = key + "/RETRIEVE"
        retrieved = self.log.results.get(retrieval_key)
        if retrieved is None:

            def retrieve():
                started = time.monotonic()
                try:
                    passages = self.index.search(query["answer"], k=5)
                except OSError as exc:
                    return {
                        **blank_outcome("timeout" if isinstance(exc, TimeoutError) else "error"),
                        "failure": type(exc).__name__,
                        "corpus_revision": self.corpus_revision,
                        "searches": 1,
                        "latency_ms": round(1000 * (time.monotonic() - started), 3),
                    }
                evidence = self.render_evidence(passages)
                tokens = self.answerer.tokenizer.encode(evidence, add_special_tokens=False)
                if len(passages) > 5 or len(tokens) > 1500:
                    raise ValueError("retriever exceeded the reading budget")
                return {
                    **blank_outcome("ok"),
                    "passage_ids": [p["passage_id"] for p in passages],
                    "evidence": evidence,
                    "evidence_tokens": len(tokens),
                    "corpus_revision": self.corpus_revision,
                    "searches": 1,
                    "latency_ms": round(1000 * (time.monotonic() - started), 3),
                }

            retrieved = self._record(retrieval_key, retrieve)
        if retrieved["status"] == "ok":
            self.generate(key + "/READ", "READ", question, evidence=retrieved["evidence"])


def paired_records(questions, gold, log, repeats, metadata):
    @cache
    def graded(qid, family, candidate):
        return grade(family, candidate, gold[qid])

    for q in questions:
        qid = q["question_id"]
        for repeat in repeats:
            search_id = f"{qid}/r{repeat}/SEARCH"
            search = joined_search(log, search_id)
            for slot in range(2):
                ctx = f"{qid}/a{slot}"
                first = log.results.get(ctx + "/FIRST", blank_outcome("missing"))
                check = log.results.get(f"{ctx}/r{repeat}/CHECK", blank_outcome("missing"))
                if first["status"] not in ("ok", "missing") and check["status"] == "missing":
                    check = {**check, "status": "error", "failure": "first answer unavailable", "attempted": False}
                outcomes = {}
                for action, record in (
                    ("ANSWER", first),
                    ("CHECK", check),
                    ("SEARCH", search),
                    ("ABSTAIN", blank_outcome("ok")),
                ):
                    out = {k: v for k, v in record.items() if k != "raw"}
                    if out["status"] == "ok" and action != "ABSTAIN":
                        out["correct"] = graded(qid, q["family"], out["answer"])
                    outcomes[action] = out
                yield {
                    **{k: q[k] for k in ("question_id", "question", "family", "split")},
                    "schema_version": 1,
                    "first_answer_id": slot,
                    "context_id": ctx,
                    "repeat_id": repeat,
                    "seed": metadata["seed"],
                    "settings_revision": metadata["settings_revision"],
                    "shard_id": metadata["shard_id"],
                    "search_id": search_id,
                    "outcomes": outcomes,
                    "synthetic": q.get("synthetic", False),
                }
