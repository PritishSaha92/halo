"""Pool Wikipedia evidence and sample background articles by seeded hash."""

import argparse
import hashlib
import heapq
import json
import sqlite3
import sys
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from .retrieval import build_index
from .sources import SOURCES, parquet_rows, read_jsonl, stable_rank, title_key, write_jsonl

TARGET = 400_000


def paragraph_key(title, text):
    return "hotpot:" + hashlib.sha256((title_key(title) + "\0" + text).encode()).hexdigest()


def chunks(key, title, text, provenance):
    words = text.split()
    for n in range(0, len(words), 200):
        yield {
            "passage_id": f"{key}:{n // 200}",
            "title": title,
            "text": " ".join(words[n : n + 200]),
            "provenance": provenance,
            "attribution": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            "license": "CC BY-SA 4.0 (HotpotQA release)"
            if key.startswith("hotpot:")
            else "CC BY-SA 3.0 / GFDL (Wikipedia dump)",
        }


def passages(root, output, target=TARGET):
    requested = defaultdict(set)
    origin_titles = defaultdict(set)
    for file in sorted((output / "gold").glob("*.jsonl")):
        for q in read_jsonl(file):
            for title in q.get("evidence_titles", []):
                key = title_key(title)
                requested[key].add("simpleqa" if q["question_id"].startswith("simpleqa:") else "trivia")
                origin_titles[key].add(title)
    selected = {
        q["question_id"][7:]
        for f in (output / "questions").glob("*.jsonl")
        for q in read_jsonl(f)
        if q["family"] == "multihop"
    }
    seen, support_map = set(), []
    count = 0
    for file in sorted((root / "hotpot/distractor").glob("*.parquet")):
        for batch in parquet_rows(file, ["id", "context", "supporting_facts"]):
            if batch["id"] not in selected:
                continue
            sought = set(map(title_key, batch["supporting_facts"]["title"]))
            gold = set()
            for title, sentences in zip(batch["context"]["title"], batch["context"]["sentences"], strict=True):
                canonical = title_key(title)
                origin_titles[canonical].add(title)
                text = " ".join(" ".join(sentences).split())
                key = paragraph_key(title, text)
                if canonical in sought and text:
                    gold.add(key)
                if key in seen:
                    continue
                seen.add(key)
                for p in chunks(
                    key,
                    title,
                    text,
                    {"source": "hotpotqa/hotpot_qa", "revision": SOURCES["hotpot"][1], "paragraph_id": key},
                ):
                    count += 1
                    yield p
            support_map.append({"question_id": "hotpot:" + batch["id"], "paragraph_ids": sorted(gold)})
    write_jsonl(output / "corpus/supporting_paragraphs.jsonl", sorted(support_map, key=lambda x: x["question_id"]))
    files = sorted((root / "wiki/20231101.en").glob("*.parquet"))
    if len(files) != 41:
        raise ValueError(f"English Wikipedia snapshot requires 41 shards, found {len(files)}")
    random_ids, matched = [], set()
    for file in files:
        for x in parquet_rows(file, ["id", "title"]):
            key = title_key(x["title"])
            if key in origin_titles:
                matched.add(key)
            if key in requested:
                continue
            rank = int(stable_rank("article:" + x["id"]), 16)
            pair = (-rank, x["id"])
            if len(random_ids) < target:
                heapq.heappush(random_ids, pair)
            elif pair > random_ids[0]:
                heapq.heapreplace(random_ids, pair)
    ranks = {id_: format(-rank, "064x") for rank, id_ in random_ids}
    write_jsonl(
        output / "corpus/missing_titles.jsonl",
        (
            {"title": key, "source_titles": sorted(origin_titles[key])}
            for key in sorted(origin_titles.keys() - matched)
        ),
    )
    wiki_provenance = {"source": SOURCES["wiki"][0], "revision": SOURCES["wiki"][1], "snapshot": SOURCES["wiki"][2]}
    with (
        tempfile.TemporaryDirectory(dir=root) as temp,
        closing(sqlite3.connect(Path(temp) / "background.sqlite")) as db,
    ):
        db.execute("CREATE TABLE article (rank TEXT PRIMARY KEY, id TEXT, title TEXT, text TEXT) WITHOUT ROWID")
        for file in files:
            for x in parquet_rows(file, ["id", "title", "text"]):
                key = title_key(x["title"])
                if key in requested:
                    for p in chunks(
                        "wiki:" + x["id"],
                        x["title"],
                        x["text"],
                        dict(**wiki_provenance, article_id=x["id"], pools=sorted(requested[key])),
                    ):
                        count += 1
                        yield p
                elif x["id"] in ranks:
                    db.execute("INSERT INTO article VALUES(?,?,?,?)", (ranks[x["id"]], x["id"], x["title"], x["text"]))
            db.commit()
        for id_, title, text in db.execute("SELECT id,title,text FROM article ORDER BY rank"):
            if count >= target:
                break
            for p in chunks("wiki:" + id_, title, text, dict(**wiki_provenance, article_id=id_, pools=["background"])):
                yield p
                count += 1
    if count < target:
        raise ValueError(f"built {count} passages of requested {target}")


def build(root, output):
    meta = build_index(output, passages(root, output), root / "tokenizer/tokenizer.json")
    artifact = output / "corpus/artifact.json"
    paths = sorted(
        x for folder in ("index", "corpus") for x in (output / folder).rglob("*") if x.is_file() and x != artifact
    )
    hashes = {}
    for p in paths:
        with p.open("rb") as f:
            hashes[p.relative_to(output).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    artifact.write_text(json.dumps(dict(**meta, sha256=hashes), indent=2) + "\n", "utf8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(build(args.source_root, args.output)) + "\n")
