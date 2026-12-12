"""Check the release commands without starting an engine or training process."""

import hashlib
import json
from pathlib import Path

import pytest

from competition.release import evaluate, rebuild, train


def test_live_invocation(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "ROOT", tmp_path / "code")
    root = tmp_path / "package"
    (root / "adapter").mkdir(parents=True)
    plan = json.loads(evaluate.PROTOCOL.read_bytes())
    for filename, key in (
        ("base.json", "base_calibration_sha256"),
        ("mean_center-final.json", "policy_calibration_sha256"),
        ("adapter/adapter_config.json", "adapter_config_sha256"),
        ("adapter/adapter_model.safetensors", "weights_sha256"),
    ):
        (root / filename).write_bytes(filename.encode())
        plan[key] = hashlib.sha256(filename.encode()).hexdigest()
    protocol = tmp_path / "pins.json"
    protocol.write_text(json.dumps(plan))
    monkeypatch.setattr(evaluate, "PROTOCOL", protocol)
    for name in plan["live"]["policies"]:
        for seed in plan["live"]["generation_seeds"]:
            args = evaluate.command(root, name, seed, tmp_path / "output")
            options = dict(zip(args[3::2], args[4::2], strict=True))
            assert args[1:3] == ["-m", "eval.judge"]
            assert options["--first-slot"] == options["--seed"] == "0"
            assert options["--generation-seed"] == str(seed)
            assert options["--cohort"] == "test"
            assert Path(options["--calibration"]).stem == name
            assert ("--adapter" in options) == (name != "base")
    (root / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        evaluate.command(root, "mean_center-final", 20261210, tmp_path / "output")
    with pytest.raises(ValueError, match="outside"):
        evaluate.command(root, "base", 20261210, tmp_path / "code" / "inside")


def test_dry_launch(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    monkeypatch.setattr(train.sys, "argv", ["train", "--export", str(tmp_path), "--run-root", str(root), "--dry-run"])
    monkeypatch.setattr(train, "load_tokenizer", lambda: None)
    monkeypatch.setattr(train, "sha", lambda _: "fixture")
    monkeypatch.setattr(
        train, "prepare", lambda *_a, **_kw: {"questions": 6000, "examples_per_arm": 11111, "forced_abstentions": 889}
    )
    calls = []
    monkeypatch.setattr(train, "launch", lambda *args, **kw: calls.append((args, kw)))
    train.main()
    assert calls == [((root.resolve(), "mean_center", 0, "fixture"), {"dry_run": True})]
    root.mkdir()
    with pytest.raises(SystemExit):
        train.main()


def test_rebuilt_split_is_byte_pinned(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_bytes(b"one")
    pins = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    rebuild.verify(tmp_path, pins)
    path.write_bytes(b"two")
    with pytest.raises(ValueError, match="differs"):
        rebuild.verify(tmp_path, pins)
