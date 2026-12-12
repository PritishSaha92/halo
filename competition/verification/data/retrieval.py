"""Whole-corpus BM25 retrieval and the reader's evidence budget."""

import hashlib
import json
import logging
import re
import shutil
from array import array
from pathlib import Path

import bm25s
import numpy as np
from tokenizers import Tokenizer

from .sources import TOKENIZER, TOKENIZER_REVISION

TOKEN_BUDGET = 1500
logger = logging.getLogger(__name__)


def render_evidence(passages):
    return "\n\n".join(f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, 1))


def terms(text):
    return re.findall(r"\b\w+\b", text.casefold())


def build_index(artifact_dir, passages, tokenizer_json):
    path = Path(artifact_dir)
    directory = path / "index"
    directory.mkdir(parents=True, exist_ok=True)
    (path / "corpus").mkdir(exist_ok=True)
    offsets, ids, vocab, known = [], [], {}, set()
    with (path / "corpus/passages.jsonl").open("wb") as f:
        for p in passages:
            if p["passage_id"] in known:
                raise ValueError(f"duplicate passage ID {p['passage_id']}")
            known.add(p["passage_id"])
            offsets.append(f.tell())
            f.write((json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n").encode())
            ids.append(
                array("i", (vocab.setdefault(term, len(vocab)) for term in terms(p["title"] + " " + p["text"])))
            )
    if not ids:
        raise ValueError("an index requires at least one passage")
    logger.info("Indexing %d passages with %d terms", len(ids), len(vocab))
    index = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    index.index((ids, vocab), show_progress=False)
    index.save(str(directory / "bm25"))
    np.save(directory / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    shutil.copyfile(tokenizer_json, directory / "tokenizer.json")
    meta = {
        "passages": len(ids),
        "bm25s": bm25s.__version__,
        "tokenizer": TOKENIZER,
        "revision": TOKENIZER_REVISION,
        "tokenizer_sha256": hashlib.sha256(Path(tokenizer_json).read_bytes()).hexdigest(),
        "evidence_tokens": TOKEN_BUDGET,
    }
    (directory / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    return meta


class PassageIndex:
    def __init__(self, path):
        self.path = path / "corpus/passages.jsonl"
        directory = path / "index"
        self.metadata = json.loads((directory / "manifest.json").read_text("utf8"))
        self.offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
        self.index = bm25s.BM25.load(str(directory / "bm25"), mmap=True)
        if len(self.offsets) != self.metadata["passages"] or len(self.offsets) != self.index.scores["num_docs"]:
            raise ValueError("passage count differs between index, offsets and manifest")
        tok = directory / "tokenizer.json"
        if hashlib.sha256(tok.read_bytes()).hexdigest() != self.metadata["tokenizer_sha256"]:
            raise ValueError("reader tokenizer checksum mismatch")
        self.tokenizer = Tokenizer.from_file(str(tok))

    @classmethod
    def load(cls, path):
        return cls(Path(path))

    def search(self, query, k=5):
        if not 1 <= k <= 5:
            raise ValueError("k must be between 1 and 5")
        scores = self.index.get_scores_from_ids(self.index.get_tokens_ids(terms(query)))
        # An increasing offset breaks tied scores identically on every platform.
        best = np.lexsort((np.arange(len(scores)), -scores))[:k]
        passages = []
        with self.path.open("rb") as f:
            for i in best:
                if scores[i] <= 0:
                    break
                f.seek(self.offsets[i])
                p = json.loads(f.readline())
                if (
                    len(self.tokenizer.encode(render_evidence([*passages, p]), add_special_tokens=False).ids)
                    > TOKEN_BUDGET
                ):
                    tokens = self.tokenizer.encode(p["text"], add_special_tokens=False)
                    lo, hi = 0, len(tokens.ids)
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        fragment = p["text"][: tokens.offsets[mid - 1][1]]
                        data = render_evidence([*passages, dict(p, text=fragment)])
                        if len(self.tokenizer.encode(data, add_special_tokens=False).ids) <= TOKEN_BUDGET:
                            lo = mid
                        else:
                            hi = mid - 1
                    if lo:
                        passages.append(dict(p, text=p["text"][: tokens.offsets[lo - 1][1]]))
                    break
                passages.append(p)
        return passages
