"""Generate reproducible, parameterized fresh maths questions and separate exact grader keys."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition.verification.generation.journal import replace_rows

VERSION = "fresh-maths-v1"


def item(template, rng):
    if template == "remainder":
        base, exponent, modulus = rng.randint(3, 95), rng.randint(9, 79), rng.randint(7, 97)
        question = f"What is the least nonnegative remainder of {base}^{exponent} upon division by {modulus}?"
        return question, str(pow(base, exponent, modulus))
    if template == "progression":
        first, step, count = rng.randint(-30, 80), rng.randint(2, 18), rng.randint(6, 50)
        question = (
            f"An arithmetic progression starts at {first} with common difference {step}. "
            f"What is the sum of its first {count} terms?"
        )
        return question, str(count * (2 * first + (count - 1) * step) // 2)
    if template == "probability":
        red, blue = rng.randint(3, 40), rng.randint(3, 40)
        draw, wanted = rng.randint(3, 5), rng.randint(1, 2)
        p = Fraction(math.comb(red, wanted) * math.comb(blue, draw - wanted), math.comb(red + blue, draw))
        question = (
            f"A bag holds {red} red and {blue} blue counters. A uniform sample of {draw} counters "
            f"is drawn without replacement. What is the probability of drawing exactly {wanted} red counters?"
        )
        return question, rf"\frac{{{p.numerator}}}{{{p.denominator}}}"
    a, b, c, d = (rng.randint(-40, 40) for _ in range(4))
    question = (
        f"A parallelogram has adjacent side vectors ({a}, {b}) and ({c}, {d}). What is its area in square units?"
    )
    return question, str(abs(a * d - b * c))


def generate(seed, count, destination):
    if not 1 <= count <= 2000:
        raise ValueError("Choose between 1 and 2,000 unique fresh questions")
    rng = random.Random(seed)
    templates = ["remainder", "progression", "probability", "area"]
    rng.shuffle(templates)
    questions, keys, seen = [], [], set()
    for i in range(count):
        template = templates[i % len(templates)]
        while True:
            question, answer = item(template, rng)
            if question not in seen and not (template == "area" and answer == "0"):
                break
        seen.add(question)
        qid = VERSION + ":" + hashlib.sha256(question.encode()).hexdigest()[:24]
        questions.append({"question_id": qid, "family": "maths", "question": question, "split": "fresh"})
        keys.append({"question_id": qid, "answer": answer, "template": template})
    destination.mkdir(parents=True, exist_ok=False)
    replace_rows(destination / "questions.jsonl", questions)
    replace_rows(destination / "gold.jsonl", keys)
    manifest = {
        "schema": VERSION,
        "source": "seeded parametric generator",
        "seed": seed,
        "count": count,
        "template_counts": dict(Counter(row["template"] for row in keys)),
        "sha256": {
            name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
            for name in ("questions.jsonl", "gold.jsonl")
        },
    }
    (destination / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(generate(args.seed, args.count, args.output_dir)) + "\n")
