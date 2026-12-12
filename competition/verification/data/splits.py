"""Select the competition partitions and audit their separation."""

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .sources import SEED, SOURCES, question_sources, stable_rank, title_key, write_jsonl

QUOTAS = {"test": 500, "panel": 150, "additional_train": 1850, "dev": 300}
NEAR = 0.85


def normalize(text):
    return " ".join(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold()))


def shingles(text):
    tokens = text.split()
    return frozenset(tuple(tokens[i : i + 3]) for i in range(max(1, len(tokens) - 2)))


class DuplicateIndex:
    """Find exact Jaccard matches via shared sorted shingle prefixes."""

    def __init__(self):
        self.exact = {}
        self.sets = {}
        self.prefixes = defaultdict(list)

    def reason(self, question):
        text = normalize(question.text)
        if text in self.exact:
            return "exact", self.exact[text]
        words = shingles(text)
        prefix = sorted(words)[: len(words) - math.ceil(NEAR * len(words)) + 1]
        candidates = set().union(*(self.prefixes.get(word, ()) for word in prefix))
        for key in sorted(candidates):
            other = self.sets[key]
            if min(len(words), len(other)) >= NEAR * max(len(words), len(other)) and len(words & other) >= NEAR * len(
                words | other
            ):
                return "near", key
        return None

    def add(self, question):
        text = normalize(question.text)
        if text in self.exact:
            return
        words = shingles(text)
        self.exact[text] = question.id
        self.sets[question.id] = words
        for word in sorted(words)[: len(words) - math.ceil(NEAR * len(words)) + 1]:
            self.prefixes[word].append(question.id)


def components(rows):
    parents = {}

    def root(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    owners = {}
    for q in rows:
        if q.family != "multihop":
            continue
        for title in q.evidence["supporting_facts"]["title"]:
            key = title_key(title)
            if key:
                parents[root(q.id)] = root(owners.setdefault(key, q.id))
    groups = defaultdict(list)
    for q in rows:
        if q.family == "multihop":
            groups[root(q.id)].append(q.id)
    return {qid: component for ids in groups.values() for component in (min(ids),) for qid in ids}


def select(rows):
    ids = [q.id for q in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate source question ID")
    component = components(rows)
    groups = defaultdict(list)
    for q in rows:
        groups[component.get(q.id, q.id)].append(q)
    ordered = sorted(groups, key=stable_rank)
    selected, stats = {}, Counter()
    used = set()
    seen = DuplicateIndex()
    for split in ("test", "transfer", "panel", "additional_train", "dev"):
        families = ("transfer",) if split == "transfer" else ("maths", "factual", "multihop")
        selected[split] = []
        for family in families:
            quota = 500 if family == "transfer" else QUOTAS[split]
            pool = "validation" if split in {"test", "transfer"} else "train"
            chosen = []
            for key in ordered:
                group = groups[key]
                if key in used or group[0].family != family or any(q.pool != pool for q in group):
                    continue
                if len(group) > quota - len(chosen):
                    continue
                candidates = []
                local = DuplicateIndex()
                for q in group:
                    if not q.answer:
                        stats[f"{split}.{family}.missing_answer"] += 1
                        continue
                    match = seen.reason(q) or local.reason(q)
                    if match:
                        stats[f"{split}.{family}.{match[0]}"] += 1
                        continue
                    candidates.append(q)
                    local.add(q)
                used.add(key)
                for q in candidates:
                    seen.add(q)
                chosen.extend(candidates)
                if len(chosen) == quota:
                    break
            if len(chosen) != quota:
                sizes = Counter(len(v) for v in groups.values() if v[0].family == family)
                raise ValueError(
                    f"{split}/{family}: found {len(chosen)} of {quota}; component sizes {dict(sizes)}; {stats}"
                )
            selected[split].extend(chosen)
        if split == "transfer":
            # Protect even unsampled validation, test and transfer questions from training and dev.
            for q in rows:
                if q.pool != "train":
                    seen.add(q)
    assignments = {}
    for split, questions in selected.items():
        for q in questions:
            key = component.get(q.id, q.id)
            if assignments.setdefault(key, split) != split:
                raise ValueError(f"component {key} crossed partitions")
    return selected, component, stats


def build(root, output):
    paths = {k: list((root / k).rglob("*.parquet")) for k in ("trivia", "hotpot", "math")}
    expected = {"trivia": 9, "hotpot": 3, "math": 7}
    if any(len(paths[k]) != n for k, n in expected.items()):
        raise ValueError(f"expected parquet inputs {expected}, found { {k: len(v) for k, v in paths.items()} }")
    rows = list(question_sources(root))
    selected, component, stats = select(rows)
    counts = {}
    files = []
    for split, items in selected.items():
        ordered = sorted(items, key=lambda q: q.id)
        counts[split] = dict(Counter(q.family for q in ordered))
        for subdir, records in [
            (
                "questions",
                ({"question_id": q.id, "question": q.text, "family": q.family, "split": split} for q in ordered),
            ),
            ("gold", (dict(question_id=q.id, answer=q.answer, aliases=q.aliases, **q.evidence) for q in ordered)),
        ]:
            name = f"{subdir}/{split}.jsonl"
            write_jsonl(output / name, records)
            files.append(name)
    hotpot = {q.id: component[q.id] for group in selected.values() for q in group if q.family == "multihop"}
    for name, lines in [
        ("splits/hotpot_components.jsonl", ({"question_id": k, "component_id": v} for k, v in sorted(hotpot.items()))),
        (
            "splits/recall200.jsonl",
            (
                {"question_id": q.id, "family": q.family}
                for family in ("factual", "multihop")
                for q in sorted(
                    (i for i in selected["panel"] if i.family == family), key=lambda i: stable_rank("recall:" + i.id)
                )[:100]
            ),
        ),
    ]:
        write_jsonl(output / name, lines)
        files.append(name)
    sizes = Counter(Counter(component.values()).values())
    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "sources": SOURCES,
        "counts": counts,
        "source_counts": dict(Counter(f"{q.family}.{q.pool}" for q in rows)),
        "eventual_training": len(selected["panel"]) + len(selected["additional_train"]),
        "duplicate_candidate_removals": dict(stats),
        "hotpot_component_sizes": dict(sorted(sizes.items())),
        "method": "NFKC casefold; words and punctuation tokens; exact text or token-trigram set Jaccard >= 0.85. "
        "Protect full held-out pools. Assign whole eligible supporting-title connected components, computed "
        "before question selection across original HotpotQA train and validation. Omit mixed-source groups. "
        "Visit groups in SHA256(seed NUL group_id) order; break ties by source order.",
        "sha256": {k: hashlib.sha256((output / k).read_bytes()).hexdigest() for k in files},
    }
    (output / "splits/manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(build(args.source_root, args.output)["counts"], sort_keys=True) + "\n")
