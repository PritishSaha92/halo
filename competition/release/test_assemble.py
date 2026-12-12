import hashlib

import pytest

from competition.release.assemble import assemble


def test_assemble_validates_input_only_files_and_never_overwrites(tmp_path):
    files = [
        ("training", "audit.jsonl", "training/export/audit.jsonl", "export/audit.jsonl"),
        ("evaluation", "adapter/weights", "model/weights", "adapter/weights"),
        ("evaluation", "retrieval/index/file", "corpus/index/file", "retrieval/index/file"),
        ("evaluation", "test/gold.jsonl", "evaluation/test/gold.jsonl", "test/gold.jsonl"),
    ]
    inventory = {"training": {}, "evaluation": {}}
    for group, name, src, _ in files:
        data = name.encode()
        path = tmp_path / src
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        inventory[group][name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (tmp_path / "evaluation" / "decisions.jsonl").write_bytes(b"excluded")
    out = tmp_path / "staged"
    assert assemble(tmp_path, out, inventory) == 4
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == {row[3] for row in files}
    with pytest.raises(FileExistsError):
        assemble(tmp_path, out, inventory)
    (tmp_path / "model/weights").write_bytes(b"X" * len(b"adapter/weights"))
    with pytest.raises(ValueError, match="SHA-256"):
        assemble(tmp_path, tmp_path / "bad", inventory)
    assert not (tmp_path / "bad").exists()
