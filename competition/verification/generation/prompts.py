"""The frozen answerer instructions and final-channel response grammar."""

import re

ANSWER_FORMAT = (
    "In the final channel give just the candidate answer inside <answer>...</answer>, "
    "followed by your probability that it is correct inside <confidence>...</confidence> "
    "(a number from 0 to 1). For maths, put only the final mathematical expression or value in the answer."
)
INSTRUCTIONS = {
    "FIRST": "Answer the question independently. " + ANSWER_FORMAT,
    "CHECK": "Review the question and the proposed first answer once. Work it out and give your final answer. "
    + ANSWER_FORMAT,
    "QUERY": "Write one short Wikipedia search query for the question. In the final channel return only one line with the query.",
    "READ": "Answer the question using the supplied Wikipedia passages as reference material. " + ANSWER_FORMAT,
}
LIMITS = {"FIRST": 1024, "CHECK": 2048, "QUERY": 256, "READ": 1024}
FINAL_HEADER = "<|channel|>final<|message|>"
_FINAL_REPLY = re.compile(
    r"\s*<answer>(?P<answer>.+?)</answer>\s*<confidence>\s*(?P<confidence>(?:[01](?:\.\d+)?|\.\d+))"
    r"\s*</confidence>\s*",
    re.DOTALL,
)


def messages(branch, question, *, proposed=None, evidence=None):
    user_text = "Question:\n" + question
    if branch == "CHECK":
        user_text += "\n\nProposed first answer:\n" + proposed
    elif branch == "READ":
        user_text += "\n\nWikipedia passages:\n" + evidence
    if "<|" in user_text or "|>" in user_text:
        raise ValueError("input contains a reserved Harmony delimiter")
    return [{"role": "developer", "content": INSTRUCTIONS[branch]}, {"role": "user", "content": user_text}]


def parse_final(text, branch):
    """Return (answer or query, confidence) only for a complete, unambiguous Harmony final message."""
    if text.count(FINAL_HEADER) != 1:
        raise ValueError("missing or ambiguous final-channel header")
    final = text.partition(FINAL_HEADER)[2].strip().removesuffix("<|return|>").strip()
    if not final or "<|" in final or "|>" in final:
        raise ValueError("malformed final channel")
    if branch == "QUERY":
        if len(final.splitlines()) != 1:
            raise ValueError("expected a single-line query")
        return final, None
    match = _FINAL_REPLY.fullmatch(final)
    if not match:
        raise ValueError("expected one answer and one confidence")
    answer = match["answer"].strip()
    if not answer or re.search(r"</?(?:answer|confidence)>", answer):
        raise ValueError("empty or ambiguous answer")
    confidence = float(match["confidence"])
    if not 0 <= confidence <= 1:
        raise ValueError("confidence outside [0,1]")
    return answer, confidence
