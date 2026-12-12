"""Four Harmony action completions scored against the same first answer."""

import json
import math

ACTIONS = ("ANSWER", "CHECK", "SEARCH", "ABSTAIN")

PRIMARY_PENALTY = 3.0
PRIMARY_TOKEN_PRICE = 0.05
PRIMARY_SEARCH_PRICE = 0.05

MAX_PROMPT_TOKENS = 1024
MAX_COMPLETION_TOKENS = 16


def policy_messages(question, answer, confidence):
    menu = (
        "Choose one action. ANSWER keeps the proposed answer. CHECK reviews it once without evidence. "
        "SEARCH retrieves evidence and answers once. ABSTAIN withholds. "
        f"A correct release earns 1, a wrong release costs {PRIMARY_PENALTY:g}, "
        f"extra generation costs {PRIMARY_TOKEN_PRICE:g} per thousand tokens "
        f"and a search costs {PRIMARY_SEARCH_PRICE:g}. Write just the action word in the final channel."
    )
    context = json.dumps(
        {"question": question, "proposed_answer": answer, "stated_confidence": confidence}, ensure_ascii=False
    )
    return [{"role": "user", "content": menu + "\n" + context}]


def completion_ids(
    tokenizer, messages, max_prompt_tokens=MAX_PROMPT_TOKENS, max_completion_tokens=MAX_COMPLETION_TOKENS
):
    def render(turns):
        return tokenizer.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=False, reasoning_effort="low"
        )

    prompt = render(messages)
    pids = tokenizer.encode(prompt, add_special_tokens=False)
    completions = {}
    for action in ACTIONS:
        full = render([*messages, {"role": "assistant", "thinking": "", "content": action}])
        if not full.startswith(prompt):
            raise ValueError("Policy template violates the training prompt/completion boundary")
        suffix = full[len(prompt) :]
        if not suffix.endswith(f"<|channel|>final<|message|>{action}<|return|>"):
            raise ValueError(f"Template did not place {action} in a closed final channel")
        ids = tokenizer.encode(suffix, add_special_tokens=False)
        if tokenizer.encode(full, add_special_tokens=False) != pids + ids:
            raise ValueError("Joint tokenization differs at the offline GRPO completion boundary")
        if len(ids) > max_completion_tokens:
            raise ValueError(f"{action} would lose its return token at the training completion cap")
        completions[action] = ids
    return pids[-max_prompt_tokens:], completions


def action_scores(send, url, model, seed, prefix, suffixes):
    batches = [prefix + suffixes[action] for action in ACTIONS]
    reply = send(
        url + "/v1/completions",
        {
            "model": model,
            "prompt": batches,
            "add_special_tokens": False,
            "prompt_logprobs": 0,
            "return_token_ids": True,
            "max_tokens": 1,
            "temperature": 0,
            "seed": seed,
        },
    )
    if reply["model"] != model:
        raise ValueError("Score response model differs from requested policy")
    choices = sorted(reply["choices"], key=lambda x: x["index"])
    if [c["index"] for c in choices] != list(range(len(ACTIONS))):
        raise ValueError("Scoring response omitted or repeated a candidate completion")
    scores = {}
    for action, tokens, choice in zip(ACTIONS, batches, choices, strict=True):
        positions = choice["prompt_logprobs"]
        if choice["prompt_token_ids"] != tokens or len(positions) != len(tokens):
            raise ValueError("Engine prompt tokens differ from the submitted training sequence")
        logps = []
        for pos in range(len(prefix), len(tokens)):
            value = positions[pos][str(tokens[pos])]["logprob"]
            if not math.isfinite(value) or value > 1e-5:
                raise ValueError(f"Invalid conditional log probability for {action} at {pos}")
            logps.append(value)
        scores[action] = math.fsum(logps)
    return scores
