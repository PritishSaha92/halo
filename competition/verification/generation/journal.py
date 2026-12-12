"""A durable append-only log of physical calls and atomically replaced paired views."""

import json
import os
from pathlib import Path


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def replace_rows(path, rows):
    temp = Path(str(path) + ".partial")
    with temp.open("wb") as stream:
        for row in rows:
            stream.write(encoded(row))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


class Journal:
    """One shard writer holds an external FileLock for the lifetime of this log."""

    def __init__(self, path):
        self.path = path
        self.results = {}
        self.attempts = {}
        with path.open("a+b") as stream:
            stream.seek(0)
            while True:
                pos = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    # A killed process can leave an incomplete final write only.
                    stream.truncate(pos)
                    break
                self._apply(json.loads(line))

    def append(self, obj):
        with self.path.open("ab") as stream:
            stream.write(encoded(obj))
            stream.flush()
            os.fsync(stream.fileno())
        self._apply(obj)

    def _apply(self, obj):
        key, attempt, phase = obj["branch_id"], obj["attempt"], obj["phase"]
        if key in self.results:
            raise ValueError(f"duplicate completed branch {key}")
        if phase == "started" and attempt == self.attempts.get(key, 0) + 1:
            self.attempts[key] = attempt
        elif phase == "finished" and self.attempts.get(key) == attempt:
            self.results[key] = obj["outcome"]
        else:
            raise ValueError(f"invalid journal transition {key} {phase} {attempt}")


def blank_outcome(status):
    return {
        "status": status,
        "answer": None,
        "confidence": None,
        "correct": None,
        "generated_tokens": 0,
        "searches": 0,
        "latency_ms": 0.0,
        "usage_known": True,
    }


def joined_search(log, search_id):
    result = blank_outcome("missing")
    result.update(query=None, passage_ids=[], search_id=search_id)
    for stage in ("QUERY", "RETRIEVE", "READ"):
        value = log.results.get(search_id + "/" + stage)
        if value is None:
            return result
        for field in ("generated_tokens", "latency_ms", "searches"):
            result[field] += value[field]
        result["usage_known"] &= value["usage_known"]
        if value["status"] != "ok":
            result.update(status=value["status"], failed_stage=stage)
            return result
        if stage == "QUERY":
            result["query"] = value["answer"]
        elif stage == "RETRIEVE":
            result["passage_ids"] = value["passage_ids"]
            result["corpus_revision"] = value["corpus_revision"]
        else:
            result.update(status="ok", answer=value["answer"], confidence=value["confidence"])
    return result
