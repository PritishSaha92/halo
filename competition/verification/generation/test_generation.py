"""Synthetic parser, retry, join and grading regression tests. No model measurements."""

import hashlib
import json
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

import pytest

from . import model, run
from .audit import audit
from .grading import grade
from .journal import Journal, blank_outcome, replace_rows
from .model import Answerer, digest, settings
from .prompts import FINAL_HEADER, messages, parse_final
from .runner import BranchRunner, CallLimit, call_seed, paired_records, read_by_id, select_rows


def test_final_channel_and_failure_status():
    final = "<answer>Paris</answer><confidence>0.84</confidence>"
    assert parse_final("<|channel|>analysis<|message|><confidence>1</confidence>" + FINAL_HEADER + final, "FIRST") == (
        "Paris",
        0.84,
    )
    for raw in (
        final,
        FINAL_HEADER + final + final,
        FINAL_HEADER + final.replace("0.84", "1.01"),
        FINAL_HEADER + final.replace("Paris", " "),
        FINAL_HEADER + final + "<|channel|>analysis",
    ):
        with pytest.raises(ValueError):
            parse_final(raw, "CHECK")
    assert parse_final(FINAL_HEADER + "Paris place<|return|>", "QUERY") == ("Paris place", None)
    with pytest.raises(ValueError):
        parse_final(FINAL_HEADER + "a\nb", "QUERY")


def test_benchmark_em_protocols():
    assert grade("factual", "AC-DC", {"answer": "Australian band", "aliases": ["AC DC"]})
    assert grade("multihop", "AC-DC", {"answer": "ACDC"})
    assert not grade("multihop", "AC DC", {"answer": "ACDC", "aliases": ["AC DC"]})
    assert not grade("factual", "101", {"answer": "100", "aliases": []})


def test_math_verify_equivalence():
    assert grade("maths", "0.5", {"question_id": "synthetic:m", "answer": r"\frac{1}{2}"})
    assert not grade("maths", "0.6", {"question_id": "synthetic:m", "answer": r"\frac{1}{2}"})


class SyntheticAnswerer:
    provenance = {"synthetic": True}

    @property
    def tokenizer(self):
        return self

    def encode(self, text, **kwargs):
        return text.split()

    def generate(self, branch, chat, seed):
        user = chat[-1]["content"]
        assert "gold-only" not in user
        assert "Proposed first answer" not in user if branch != "CHECK" else "Proposed first answer" in user
        assert "Wikipedia passages" not in user if branch != "READ" else "Wikipedia passages" in user
        answer = {"FIRST": "correct", "CHECK": "wrong", "READ": "correct", "QUERY": "test query"}[branch]
        return {**blank_outcome("ok"), "answer": answer, "confidence": 0.9, "generated_tokens": 13, "seed": seed}


class SyntheticIndex:
    def search(self, query, k):
        assert (query, k) == ("test query", 5)
        return [{"passage_id": "p0", "title": "synthetic", "text": "fictional reference"}]


def test_deferred_grading_cold_resume_without_key(tmp_path_factory, monkeypatch):
    tmp_path = tmp_path_factory.mktemp("q")
    questions = tmp_path / "questions.jsonl"
    row = {"question_id": "fixture:1", "family": "factual", "question": "Which?", "split": "test"}
    replace_rows(questions, [row])
    deployment = tmp_path / "deployment.json"
    deployment.write_text("{}", encoding="utf8")
    monkeypatch.setenv("VLLM_SERVER_URL", "http://fixture.invalid")
    monkeypatch.setattr(run, "Answerer", lambda *args: SyntheticAnswerer())
    monkeypatch.setattr(run, "paired_records", lambda *args: pytest.fail("graded records requested"))
    args = [
        "run",
        "--defer-grading",
        "--questions",
        str(questions),
        "--split",
        "test",
        "--deployment",
        str(deployment),
        "--output",
        str(tmp_path / "raw"),
    ]
    options = Namespace(
        defer_grading=True,
        gold=None,
        materialize_only=False,
        split="test",
        seed=20261210,
        per_family=None,
        shard_index=0,
        shard_count=1,
        questions=questions,
        deployment=deployment,
        output=tmp_path / "raw",
        actions=["ANSWER", "CHECK"],
        repeat_ids=[0],
        max_new_calls=1,
        corpus_revision=None,
    )
    assert run.run(options)["stop"] == "call_limit"
    options.max_new_calls = None
    result = run.run(options)
    assert result["physical_finished"] == {"FIRST": 2, "CHECK": 2}
    journal = Path(result["journal"])
    original = journal.read_bytes()
    assert run.run(options) == result and journal.read_bytes() == original
    assert not list(journal.parent.glob("paired-*.jsonl"))
    replace_rows(questions, [{**row, "answer": "gold-only"}])
    with pytest.raises(ValueError, match="question-only"):
        run.run(options)
    monkeypatch.setattr(sys, "argv", [*args, "--gold", str(tmp_path / "forbidden.jsonl")])
    with pytest.raises(SystemExit):
        run.arguments()


def test_branch_resume_and_shared_search(tmp_path):
    questions = [
        {"question_id": "synthetic:1", "family": "factual", "question": "Which?", "split": "panel", "synthetic": True}
    ]
    gold = {"synthetic:1": {"answer": "correct", "aliases": ["gold-only"]}}
    meta = {"settings_revision": "synthetic-v1", "seed": 123, "shard_id": "0-of-1"}
    path = tmp_path / "events.jsonl"

    def runner(limit=None):
        return BranchRunner(
            Journal(path), SyntheticAnswerer(), 123, limit, SyntheticIndex(), lambda p: p[0]["text"], "synthetic-index"
        )

    with pytest.raises(CallLimit):
        runner(1).run(questions, {"ANSWER", "CHECK"}, [0])
    assert list(Journal(path).results) == ["synthetic:1/a0/FIRST"]
    runner().run(questions, {"ANSWER", "CHECK"}, [0])
    partial = list(paired_records(questions, gold, Journal(path), [0], meta))
    assert all(r["outcomes"]["SEARCH"]["status"] == "missing" for r in partial)
    with pytest.raises(CallLimit):
        runner(1).run(questions, {"SEARCH"}, [0])
    before_read = Journal(path)
    assert len(before_read.results) == 6
    assert "synthetic:1/r0/SEARCH/QUERY" in before_read.results
    assert "synthetic:1/r0/SEARCH/READ" not in before_read.results
    runner().run(questions, {"SEARCH"}, [0])
    before = path.read_bytes()
    runner().run(questions, {"ANSWER", "CHECK", "SEARCH"}, [0])
    assert path.read_bytes() == before
    log = Journal(path)
    rows = list(paired_records(questions, gold, log, [0], meta))
    assert len(rows) == 2 and all(row["synthetic"] for row in rows)
    assert rows[0]["search_id"] == rows[1]["search_id"]
    assert len({r["context_id"] for r in rows}) == 2
    for row in rows:
        choices = row["outcomes"]
        assert choices["ANSWER"]["correct"] and not choices["CHECK"]["correct"]
        assert choices["SEARCH"]["correct"]
        assert choices["SEARCH"]["generated_tokens"] == 26
        assert choices["SEARCH"]["searches"] == 1
        assert choices["SEARCH"]["passage_ids"] == ["p0"]
        assert choices["ABSTAIN"]["answer"] is None
    stages = Counter(k.rsplit("/", 1)[1] for k in log.results)
    assert stages == {"FIRST": 2, "CHECK": 2, "QUERY": 1, "READ": 1, "RETRIEVE": 1}
    assert sum(r["generated_tokens"] for r in log.results.values()) == 6 * 13
    assert call_seed(123, "synthetic:1/a0/FIRST") != call_seed(123, "synthetic:1/a1/FIRST")
    assert digest(rows) == digest(list(paired_records(questions, gold, Journal(path), [0], meta)))


def test_interrupted_call_and_partial_tail(tmp_path):
    path = tmp_path / "events.jsonl"
    journal = Journal(path)
    journal.append({"branch_id": "x", "attempt": 1, "phase": "started"})
    with path.open("ab") as stream:
        stream.write(b'{"phase":"finished"')
    recovered = Journal(path)
    assert recovered.results == {} and recovered.attempts == {"x": 1}
    recovered.append({"branch_id": "x", "attempt": 2, "phase": "started"})
    recovered.append({"branch_id": "x", "attempt": 2, "phase": "finished", "outcome": blank_outcome("timeout")})
    assert Journal(path).results["x"]["status"] == "timeout"
    assert len([json.loads(line) for line in path.read_bytes().splitlines()]) == 3


def test_shards_equal_unsharded_selection():
    rows = {
        str(i): {"question_id": str(i), "family": ("maths", "factual")[i % 2], "split": "panel"} for i in range(30)
    }
    selected = list(select_rows(rows, "panel", 20261210, 5, 0, 1))
    distributed = [row for shard in range(4) for row in select_rows(rows, "panel", 20261210, 5, shard, 4)]
    assert Counter(r["family"] for r in selected) == {"maths": 5, "factual": 5}
    assert sorted(r["question_id"] for r in distributed) == sorted(r["question_id"] for r in selected)
    assert len({r["question_id"] for r in distributed}) == 10


def test_prompts_exclude_first_answer_from_query_and_reading():
    assert "secret" not in str(messages("QUERY", "Which?", proposed="secret"))
    assert "secret" not in str(messages("READ", "Which?", proposed="secret", evidence="passage"))


@pytest.mark.parametrize(
    ("finish", "text", "status"),
    [
        ("stop", "<|channel|>analysis<|message|><answer>wrong</answer><confidence>1</confidence>", "parse_error"),
        ("length", FINAL_HEADER + "<answer>Paris</answer><confidence>1</confidence>", "truncated"),
        ("stop", FINAL_HEADER + "<answer>Paris</answer><confidence>0.45</confidence>", "ok"),
    ],
)
def test_completion_status_and_token_accounting(monkeypatch, finish, text, status):
    class Tokenizer:
        @staticmethod
        def apply_chat_template(chat, **kwargs):
            assert kwargs["reasoning_effort"] == "low" and kwargs["add_generation_prompt"]
            return {"input_ids": [1, 42]}

    def reply(url, payload):
        assert url.endswith("/v1/completions")
        assert payload["seed"] == 27 and payload["max_tokens"] == 2048
        assert not payload["skip_special_tokens"]
        return {
            "model": model.MODEL,
            "choices": [{"text": text, "finish_reason": finish}],
            "usage": {"completion_tokens": 14},
        }

    monkeypatch.setattr(model, "transport", reply)
    answerer = Answerer.__new__(Answerer)
    answerer.url = "http://localhost"
    answerer.tokenizer = Tokenizer()
    output = answerer.generate("CHECK", messages("CHECK", "Where?", proposed="test"), 27)
    assert output["status"] == status and output["generated_tokens"] == 14 and output["raw"] == text
    assert (output["confidence"] == 0.45) == (status == "ok")


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ({"model": model.MODEL, "choices": []}, "error"),
        ({"model": model.MODEL, "choices": [{"text": "kept", "finish_reason": "stop"}]}, "error"),
        (json.JSONDecodeError("bad JSON", "", 0), "error"),
        (TimeoutError(), "timeout"),
    ],
)
def test_failed_completion_is_durable(monkeypatch, reply, status):
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return {"input_ids": [1, 42]}

    def transport(url, payload):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(model, "transport", transport)
    answerer = Answerer.__new__(Answerer)
    answerer.url = "http://localhost"
    answerer.tokenizer = Tokenizer()
    output = answerer.generate("CHECK", messages("CHECK", "Where?", proposed="test"), 27)
    assert output["status"] == status and not output["usage_known"] and output["seed"] == 27
    if isinstance(reply, dict) and reply["choices"]:
        assert output["raw"] == "kept"


def test_external_audit_replays_prompt_ids_and_rejects_tampered_pairs(tmp_path, monkeypatch):
    q = {"question_id": "synthetic:f1", "family": "factual", "question": "Which?", "split": "panel", "synthetic": True}
    questions, gold, view = (tmp_path / name for name in ("q.jsonl", "g.jsonl", "paired-r0.jsonl"))
    replace_rows(questions, [q])
    replace_rows(gold, [{"question_id": q["question_id"], "answer": "correct", "aliases": []}])

    class Tokenizer:
        def apply_chat_template(self, chat, **kwargs):
            return {"input_ids": list(bytes.fromhex(digest(chat)))}

        def encode(self, text, **kwargs):
            return list(text.encode())

    def reply(url, payload):
        raw = FINAL_HEADER + (
            "test query" if payload["max_tokens"] == 256 else "<answer>correct</answer><confidence>0.7</confidence>"
        )
        return {
            "model": model.MODEL,
            "choices": [{"text": raw, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 12},
        }

    monkeypatch.setattr(model, "transport", reply)
    answerer = Answerer.__new__(Answerer)
    answerer.url = "http://localhost"
    answerer.tokenizer, answerer.provenance = Tokenizer(), {"synthetic": True}
    log = Journal(tmp_path / "events.jsonl")
    BranchRunner(
        log,
        answerer,
        7,
        index=SyntheticIndex(),
        render_evidence=lambda p: p[0]["text"],
        corpus_revision="synthetic-index",
    ).run([q], {"ANSWER", "CHECK", "SEARCH"}, [0])
    meta = {
        "schema_version": 1,
        "settings": settings(),
        "settings_revision": digest(settings()),
        "shard_id": "0-of-1",
        "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
        "split": "panel",
        "seed": 7,
        "per_family": None,
        "selected_ids_sha256": digest([q["question_id"]]),
    }
    replace_rows(tmp_path / "meta.json", [meta])
    replace_rows(tmp_path / f"deployment-{digest(answerer.provenance)}.json", [answerer.provenance])
    pairs = list(paired_records([q], read_by_id(gold), log, [0], meta))
    replace_rows(view, pairs)
    prefix = tmp_path / "interrupted.jsonl"
    prefix.write_bytes((tmp_path / "events.jsonl").read_bytes().splitlines(keepends=True)[0])
    report = audit(view, questions, gold, answerer.tokenizer, prior_journal=prefix)
    assert report["verified_prefix"]["bytes"] == prefix.stat().st_size
    prefix.write_bytes(b"edited prefix")
    with pytest.raises(ValueError, match="lost its prefix"):
        audit(view, questions, gold, answerer.tokenizer, prior_journal=prefix)
    assert report["synthetic_contexts"] == 2 and report["distinct_search_ids"] == report["physical_searches"] == 1
    assert report["physical_search_generation_tokens"] == 24 and report["always_search_extra_tokens"] == 48
    assert set(report["complete_record_inspection"]) == {"factual"}
    pairs[0]["outcomes"]["SEARCH"]["confidence"] = 1.0
    replace_rows(view, pairs)
    with pytest.raises(ValueError, match="rejoined"):
        audit(view, questions, gold, answerer.tokenizer)


@pytest.mark.parametrize(("exc", "expected"), [(TimeoutError(), "timeout"), (OSError(), "error")])
def test_failed_lookup_is_charged_once_and_next_question_finishes(tmp_path, exc, expected):
    class Index(SyntheticIndex):
        count = 0

        def search(self, query, k):
            self.count += 1
            if self.count == 1:
                raise exc
            return super().search(query, k)

    questions = [
        {"question_id": f"synthetic:{i}", "family": "factual", "question": "Which?", "split": "panel"}
        for i in range(2)
    ]
    gold = {q["question_id"]: {"answer": "correct", "aliases": []} for q in questions}
    index = Index()
    path = tmp_path / "events.jsonl"
    for _ in range(2):
        runner = BranchRunner(
            Journal(path),
            SyntheticAnswerer(),
            1,
            index=index,
            render_evidence=lambda p: p[0]["text"],
            corpus_revision="synthetic-index",
        )
        runner.run(questions, {"SEARCH"}, [0])
    assert index.count == 2
    first, _, second, _ = paired_records(
        questions, gold, Journal(path), [0], {"shard_id": "0", "seed": 1, "settings_revision": "s"}
    )
    failed = first["outcomes"]["SEARCH"]
    assert failed["status"] == expected and failed["failed_stage"] == "RETRIEVE"
    assert failed["searches"] == 1 and failed["generated_tokens"] == 13
    assert first["search_id"] + "/READ" not in Journal(path).results
    assert second["outcomes"]["SEARCH"]["status"] == "ok"
