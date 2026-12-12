"""Pinned question sources and their grader-only annotations."""

import ast
import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow.parquet as pq

SEED = 20261210
SOURCES = {
    "trivia": ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f", "rc.wikipedia"),
    "hotpot": ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", "distractor"),
    "math": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", "all seven subjects"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "default"),
    "simpleqa": ("basicv8vc/SimpleQA", "e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94", "default"),
    "wiki": ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "20231101.en"),
}
TOKENIZER_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
TOKENIZER = "unsloth/gpt-oss-20b-BF16"


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", unquote(title)).replace("_", " ").casefold().split())


def stable_rank(value, seed=SEED):
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="\n") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as stream:
        yield from (json.loads(line) for line in stream)


@dataclass
class Question:
    id: str
    family: str
    text: str
    pool: str
    answer: str
    aliases: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=128):
        yield from batch.to_pylist()


def boxed(solution):
    """Read the last balanced boxed or fboxed span from a MATH solution."""
    starts = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", solution))
    for start in reversed(starts):
        depth = 1
        for i in range(start.end(), len(solution)):
            if solution[i] == "{" and solution[i - 1] != "\\":
                depth += 1
            if solution[i] == "}" and solution[i - 1] != "\\":
                depth -= 1
            if not depth:
                return solution[start.end() : i].strip()
    return ""


def question_sources(root):
    for file in sorted((root / "trivia/rc.wikipedia").glob("*.parquet")):
        pool = file.name.split("-")[0]
        for x in parquet_rows(file, ["question_id", "question", "answer", "entity_pages.title"]):
            answer = x["answer"] or {}
            yield Question(
                "trivia:" + x["question_id"],
                "factual",
                x["question"],
                pool,
                answer.get("value") or "",
                answer.get("aliases") or [],
                {"evidence_titles": x["entity_pages"]["title"]},
            )
    for file in sorted((root / "hotpot/distractor").glob("*.parquet")):
        pool = file.name.split("-")[0]
        for x in parquet_rows(file, ["id", "question", "answer", "supporting_facts"]):
            yield Question(
                "hotpot:" + x["id"],
                "multihop",
                x["question"],
                pool,
                x["answer"],
                evidence={"supporting_facts": x["supporting_facts"]},
            )
    for file in sorted((root / "math").glob("*/train*.parquet")):
        for i, x in enumerate(parquet_rows(file, ["problem", "level", "solution"])):
            if x["level"] in {f"Level {n}" for n in (2, 3, 4, 5)}:
                yield Question(f"math:{file.parent.name}:{i}", "maths", x["problem"], "train", boxed(x["solution"]))
    for x in read_jsonl(root / "math500/test.jsonl"):
        yield Question("math500:" + x["unique_id"], "maths", x["problem"], "validation", x["answer"])
    with (root / "simpleqa/simple_qa_test_set.csv").open(encoding="utf8") as f:
        for i, x in enumerate(csv.DictReader(f)):
            urls = ast.literal_eval(x["metadata"])["urls"]
            titles = []
            for url in urls:
                parts = urlsplit(url)
                if parts.hostname in {"en.wikipedia.org", "en.m.wikipedia.org"} and parts.path.startswith("/wiki/"):
                    titles.append(unquote(parts.path[6:]).replace("_", " "))
            yield Question(
                f"simpleqa:{i}",
                "transfer",
                x["problem"],
                "validation",
                x["answer"],
                evidence={"evidence_titles": sorted(set(titles)), "source_urls": urls},
            )
