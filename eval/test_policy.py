"""Synthetic vLLM responses for target-token alignment and policy selection."""

import pytest

from eval.paired import ACTIONS
from eval.policy import action_scores, completion_ids, policy_messages


def test_teacher_forcing_sums_target_tokens_only_on_the_completion():
    prefix = [99, 98]
    suffixes = {act: [i + 10, i + 20] for i, act in enumerate(ACTIONS)}

    def fake(url, payload):
        assert url == "http://example.invalid/v1/completions"
        assert payload["model"] == "synthetic-adapter" and payload["prompt_logprobs"] == 0
        choices = []
        for i, ids in enumerate(payload["prompt"]):
            assert ids == prefix + suffixes[ACTIONS[i]]
            choices.append(
                {
                    "index": i,
                    "prompt_token_ids": ids,
                    "prompt_logprobs": [
                        None,
                        {"98": {"logprob": -1000}},
                        {str(ids[2]): {"logprob": -i}, "100": {"logprob": 0}},
                        {str(ids[3]): {"logprob": -2 * (3 - i)}, "101": {"logprob": 0}},
                    ],
                }
            )
        return {"model": "synthetic-adapter", "choices": list(reversed(choices))}

    scores = action_scores(fake, "http://example.invalid", "synthetic-adapter", 7, prefix, suffixes)
    assert scores == {"ANSWER": -6, "CHECK": -5, "SEARCH": -4, "ABSTAIN": -3}


def test_policy_checks_token_boundary_and_final_channel():
    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": False, "reasoning_effort": "low"}
            if len(turns) == 1:
                return "prompt"
            assistant = turns[-1]
            assert assistant["thinking"] == ""
            return f"prompt<|start|>assistant<|channel|>final<|message|>{assistant['content']}<|return|>"

        def encode(self, value, **kwargs):
            assert not kwargs["add_special_tokens"]
            return list(value.encode())

    messages = policy_messages("Q?", "untrusted proposal", 0.5)
    prefix, completions = completion_ids(Tokenizer(), messages, max_prompt_tokens=3, max_completion_tokens=128)
    assert bytes(prefix).decode() == "mpt"
    assert bytes(completions["CHECK"]).endswith(b"CHECK<|return|>")

    with pytest.raises(ValueError, match="training completion cap"):
        completion_ids(Tokenizer(), messages)

    class WrongChannel(Tokenizer):
        def apply_chat_template(self, turns, **kwargs):
            return super().apply_chat_template(turns, **kwargs).replace("final", "analysis")

    with pytest.raises(ValueError, match="closed final channel"):
        completion_ids(WrongChannel(), messages)
