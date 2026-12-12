"""Exercise receipt verification using only fabricated decisions and inputs."""

import json

import pytest

from competition.verification.replication import live_summary as live

PLAN = live.load(live.HERE / "saturday-protocol.json")


def example():
    return {
        "question_id": "q",
        "context_id": "q/a0",
        "family": "maths",
        "split": "test",
        "action": "SEARCH",
        "first_answer_id": 0,
        "first_status": "ok",
        "first_usage_known": True,
        "first_generated_tokens": 12,
        "extra_usage_known": True,
        "known_extra_tokens": 50,
        "searches": 1,
        "selected_status": "ok",
        "calibrated_confidence": 0.75,
        "released": True,
        "correct_release": True,
    }


def write(path, obj):
    path.write_bytes(json.dumps(obj).encode() + b"\n")
    return live.file_sha(path)


def test_complete_matrix(tmp_path, monkeypatch):
    here = tmp_path / "synthetic"
    here.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    plan = {**PLAN, "live": dict(PLAN["live"], questions=1)}
    write(here / "saturday-protocol.json", plan)
    write(here / "selection-lock.json", {"template_sha256": "test-template"})
    monkeypatch.setattr(live, "HERE", here)
    q, g = tmp_path / "questions", tmp_path / "keys"
    qhash = write(q, {"question_id": "q", "family": "maths", "split": "test"})
    ghash = write(g, {"question_id": "q", "key": 7})
    write(data / "split-manifest.json", {"sha256": {"questions/test.jsonl": qhash, "gold/test.jsonl": ghash}})
    for seed in plan["live"]["generation_seeds"]:
        for policy in plan["live"]["policies"]:
            base = policy == "base"
            d = tmp_path / str(seed) / policy
            d.mkdir(parents=True)
            row = dict(example(), correct_release=not base)
            common = {
                "deployment": {"image": live.IMAGE, "launch_line": "fixture"},
                "questions_sha256": qhash,
                "decisions_sha256": write(d / "decisions.jsonl", row),
                "generation_seed": seed,
                "split": "test",
                "calibration_sha256": plan["base_calibration_sha256" if base else "policy_calibration_sha256"],
                "policy": {
                    "policy": live.MODEL if base else policy,
                    "seed": 0,
                    "rendered_template_sha256": "test-template",
                    "policy_revision": plan["model_tokenizer_revision" if base else "weights_sha256"],
                },
            }
            measures = {"utility": -3.0525 if base else 0.9475, "coverage": 1, "released_error": int(base)}
            score = dict(
                **common,
                gold_sha256=ghash,
                settings_revision=plan["settings"],
                first_answer_slots=[0],
                corpus_revision=plan["corpus"],
                physical_unknown_usage_calls=0,
                unavailable={},
                operating_thresholds={"primary": 0.75},
                primary_costs=plan["primary_costs"],
                physical_calls={"FIRST": 1},
                physical_known_generated_tokens=62,
                pooled={"policies": {"primary": {k: {"estimate": v} for k, v in measures.items()}}},
            )
            receipt = dict(
                **common,
                mode="test evaluation",
                first_slot="0",
                questions=1,
                total_seconds=40,
                gpu="fixture B200",
                score_sha256=write(d / "score.json", score),
                adapter_config_sha256=None if base else plan["adapter_config_sha256"],
            )
            write(d / "receipt.json", receipt)
    assert live.combine(tmp_path, q, g, "test")["difference"] == pytest.approx(4)
    write(d / "decisions.jsonl", dict(row, first_answer_id=1))
    with pytest.raises(ValueError, match="Invalid evidence"):
        live.combine(tmp_path, q, g, "test")
    receipt["decisions_sha256"] = score["decisions_sha256"] = write(
        d / "decisions.jsonl", dict(row, correct_release=False)
    )
    receipt["score_sha256"] = write(d / "score.json", score)
    write(d / "receipt.json", receipt)
    with pytest.raises(ValueError, match="Independent calculation"):
        live.combine(tmp_path, q, g, "test")


def test_forced_abstention_in_denominator():
    row = dict(
        example(),
        action="ABSTAIN",
        first_status="parse_error",
        searches=0,
        known_extra_tokens=0,
        calibrated_confidence=None,
        released=False,
        correct_release=False,
    )
    values = live.decision_totals([row], {"q": row}, PLAN["primary_costs"], 0.75)
    assert values["questions"] == 1 and values["coverage"] == 0 and values["released_error"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"first_answer_id": 1},
        {"extra_usage_known": False},
        {"action": "ANSWER"},
        {"first_status": "parse_error"},
        {"calibrated_confidence": 0.74},
    ],
)
def test_corrupt_row(bad):
    with pytest.raises(ValueError):
        live.decision_totals([dict(example(), **bad)], {"q": example()}, PLAN["primary_costs"], 0.75)
