"""Minimal reconstruction checks. No network or competition records needed."""

import pytest

from competition.release.restore_questions import factual_records, restore
from eval.policy import policy_messages


def test_rebuild_question_excludes_grading_keys():
    key = "trivia:example"
    row = {"upstream_id": key, "candidate": "2", "confidence": 0.6}
    source = {
        key: {
            "question": "One plus one?",
            "answer": {"value": "two", "aliases": ["2"]},
            "entity_pages": {"title": ["Addition"]},
        }
    }
    assert restore(row, "questions", source) == {
        "question_id": key,
        "question": "One plus one?",
        "family": "factual",
        "split": "test",
    }
    assert restore(row, "gold", source) == {
        "question_id": key,
        "answer": "two",
        "aliases": ["2"],
        "evidence_titles": ["Addition"],
    }
    target = {"role": "assistant", "content": "ANSWER"}
    prompt = policy_messages("One plus one?", "2", 0.6)
    assert restore({**row, "target": target}, "sft", source)["prompt"] == [*prompt, target]
    completions = ["ANSWER", "CHECK", "SEARCH", "ABSTAIN"]
    rewards = [1, -3, 0.95, 0]
    assert restore({**row, "completions": completions, "rewards": rewards}, "grpo", source) == {
        "prompt": prompt,
        "reasoning_effort": "low",
        "completions": completions,
        "rewards": rewards,
    }
    plain = {"question_id": "other"}
    assert restore(plain, "questions", source) == plain


def test_reconstruction_rejects_missing_sources(tmp_path):
    with pytest.raises(ValueError, match="nine"):
        factual_records(tmp_path)
    with pytest.raises(KeyError):
        restore({"upstream_id": "missing"}, "questions", {})
