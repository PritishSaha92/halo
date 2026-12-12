"""Check replay privacy, application rubrics and the provenance of card values."""

import json
from collections import Counter

import pytest

from competition.release import replay


def test_rubric_kept_out_of_questions():
    questions, rubric = [
        list(map(json.loads, (replay.HERE / f"application-{file}.jsonl").read_bytes().splitlines()))
        for file in ("questions", "rubric")
    ]
    assert len({row["question"] for row in questions}) == len(questions) == 24
    assert len({row["question_id"] for row in questions}) == 24
    assert [q["question_id"] for q in questions] == [a["question_id"] for a in rubric]
    assert all(set(q) == {"question_id", "question", "family", "split"} and q["split"] == "fresh" for q in questions)
    assert Counter(a["expected_behavior"] for a in rubric) == {"answer": 16, "withhold": 8}
    assert all((a["answer"] is None) == (a["expected_behavior"] == "withhold") for a in rubric)


def test_content_is_escaped():
    branch = {"answer": "<script>", "query": "<style>", "passage_ids": ["<embed>"], "status": "ok"}
    effect = {"released": False, "extra_tokens": 10, "searches": 1, "utility": -0.0505, "p": 0.5}
    rendered = replay.outcome({"outcomes": {"SEARCH": branch}}, "SEARCH", effect, ["SEARCH", "ABSTAIN"])
    assert "Withheld" in rendered and "-0.05050" in rendered
    assert "&lt;script&gt;" in rendered and "&lt;style&gt;" in rendered and "&lt;embed&gt;" in rendered
    assert all(tag not in rendered for tag in ("<script>", "<style>", "<embed>"))


def test_exact_input_pins(tmp_path):
    (tmp_path / "selection.jsonl").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unexpected development artifact"):
        replay.pinned(tmp_path, "selection.jsonl")


def test_pin_consistency():
    cards = replay.HERE / "cards"
    verification = replay.HERE.parent / "verification"
    source = json.loads((verification / "replication/selection-lock.json").read_bytes())
    model = (cards / "model.md").read_text(encoding="utf8")
    for field in ("weights_sha256", "calibration_sha256"):
        assert source["selected_revision"][field] in model
    assert source["model_and_tokenizer_revision"] in model
    assert (
        replay.PINS["seed-zero/calibration/mean_center-final.json"]
        == source["selected_revision"]["calibration_sha256"]
    )
    training = (cards / "training.md").read_text(encoding="utf8")
    evaluation = (cards / "evaluation.md").read_text(encoding="utf8")
    corpus = (cards / "corpus.md").read_text(encoding="utf8")
    assert source["training_export_sha256"] in training
    sources = json.loads((verification / "data/split-manifest.json").read_bytes())["sources"]
    for name, contents in (
        ("trivia", training),
        ("math", training),
        ("hotpot", training),
        ("math500", evaluation),
        ("trivia", evaluation),
        ("hotpot", evaluation),
        ("simpleqa", evaluation),
        ("wiki", corpus),
    ):
        assert sources[name][1] in contents
    assert all("White Circle Halo Competition" in item for item in (model, training, evaluation, corpus))
