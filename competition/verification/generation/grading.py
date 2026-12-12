"""Exact-match protocols for TriviaQA and HotpotQA and symbolic equivalence for MATH."""

import json
import os
import re
import string
import subprocess
import sys

_TRIVIA_PUNCT = dict.fromkeys(map(ord, string.punctuation + "‘’´"), " ")
_HOTPOT_PUNCT = dict.fromkeys(map(ord, string.punctuation), None)


def normalized_answer(answer, family):
    punctuation = _TRIVIA_PUNCT if family == "factual" else _HOTPOT_PUNCT
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", answer.lower().translate(punctuation)).split())


def _math_equal(candidate, reference, timeout):
    from math_verify import LatexExtractionConfig, parse, verify  # noqa: PLC0415

    def math_value(value):
        value = value.strip().strip("$")
        return parse(r"\boxed{" + value + "}", extraction_config=[LatexExtractionConfig()], parsing_timeout=timeout)

    expected = math_value(reference)
    if not expected:
        raise ValueError("Math-Verify could not parse the supplied gold answer")
    prediction = math_value(candidate)
    return bool(prediction and verify(expected, prediction, timeout_seconds=timeout))


def grade(family, candidate, gold):
    if family == "maths":
        if os.name == "nt":
            # Math-Verify 0.9.0's timeout spawns a nested function that Windows cannot pickle.
            worker = subprocess.run(
                [sys.executable, "-m", "competition.verification.generation.grading"],
                input=json.dumps([candidate, gold["answer"]]),
                text=True,
                capture_output=True,
                timeout=20,
                check=True,
            )
            return json.loads(worker.stdout)
        return _math_equal(candidate, gold["answer"], 5)
    if family not in ("factual", "multihop", "transfer"):
        raise ValueError(f"unsupported family {family!r}")
    references = [gold["answer"]]
    if family == "factual":
        references.extend(gold["aliases"])
    normalized = normalized_answer(candidate, family)
    return any(normalized == normalized_answer(ref, family) for ref in references)


if __name__ == "__main__":
    candidate, reference = json.load(sys.stdin)
    json.dump(_math_equal(candidate, reference, None), sys.stdout)
