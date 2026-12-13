---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
library_name: peft
language:
- en
tags:
- lora
- grpo
- verification
---

# Choosing when to verify with gpt-oss-20b

White Circle Halo Competition · GPT-OSS post-training track · Model card

[Read the research write-up](https://huggingface.co/spaces/Pritish92/halo-when-to-verify) · [Try the interactive demo](https://pritish92-halo-when-to-verify.static.hf.space/explorer.html)

This rank-32 LoRA adapter chooses one action after the frozen answerer proposes an answer and states its confidence. The four actions keep the answer (ANSWER), request one review (CHECK), retrieve evidence and read it (SEARCH), or withhold the answer (ABSTAIN). The frozen model performs the actual answering, reviewing, querying and reading. The adapter serves only the decision step.

## Deployment

Use `unsloth/gpt-oss-20b-BF16` at `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` with the same tokenizer. Load the selected adapter as `mean_center-final` in Halo's `vllm-0.32.0-1.3.1` image with Triton MoE, LoRA enabled and maximum rank 32. The SHA-256 of the selected adapter weights is `1a58114ce2223a9fdca9409ad0a752b9e197af92e5794ed81f4588ca23820aeb`. The selected policy calibration SHA-256 is `5be9483bfd0b6b884e87ac481b40ea0355ddc12218f9f0525a57d98ccbdaba0b`.

Use the supplied policy renderer and the four complete Harmony suffixes in the stated order. Pick the highest sum of completion-token log probabilities. Resolve exact ties in menu order. A missing usable first answer forces abstention. For a candidate, use the corresponding development-fitted isotonic map and release only at calibrated confidence of at least 0.75. Apply the same rule after CHECK or SEARCH. The decision input excludes reference answers, family identifiers, retrieved passages, grades and future branch outcomes.

## Training and model selection

Halo 1.3.1 offline GRPO trained the adapter for two epochs on one eight-B200 node. It targets query and value projections, keeps attention sinks live, uses a learning rate of 0.0001 and applies a probability-weighted DAPO objective. The method subtracts each four-action group's mean reward and preserves the scale of between-action differences. The selected weights come from the final epoch of seed 0, step 1,390.

Training covered 11,111 eligible decisions from 6,000 questions. Another 889 first-answer slots forced abstention and remained in the audit. Two disjoint sets of 450 questions determined calibration and model selection. The comparison used SFT and mean-centered GRPO at training seeds 0, 1 and 2. The z-normalized comparison has seed-zero results only.

## Held-out live evaluation

The primary deployment passed each question through generation, action selection, intervention if chosen, release and grading. The comparison changes the decision adapter and uses each policy's own frozen calibration. Across 1,500 questions and three matched generation seeds, utility per question averaged 0.067253 for the prompted base and 0.290363 for this checkpoint. The gain of 0.223110 had a question-bootstrap 95% interval of +0.188934 to +0.257363.

| Policy | Correct | Wrong | Coverage | Error among releases |
|---|---:|---:|---:|---:|
| Prompted base | 1,202 | 295 | 33.27% | 19.71% |
| Selected adapter | 1,769 | 150 | 42.64% | 7.82% |

Each row aggregates 4,500 decisions on the same 1,500 questions. The calibrated release threshold was 0.75. A correct delivery earned one unit. A wrong delivery cost three units, an executed lookup cost 0.05 and each thousand extra generated tokens cost 0.05. The gain was smallest on multi-hop questions. This deployment study does not separate the effects of reward information, objective and class imbalance.

## Interpretation and limits

On the 900 development-selection slots this checkpoint delivered 376 correct and 40 wrong answers. The other 484 slots had no release. These results were used for selection. A small ordinary-prompt check scored 62 of 64 with the adapter enabled and 61 of 64 for the base. It cannot rule out regressions. Strict numerical agreement between trainer and serving scores failed during smoke testing. Keep the deployment settings fixed and report any action flips. The cost coefficients represent one research preference. Applications with different error costs require separate validation.

## Package layout

The two adapter files are at the repository root. Place them in the evaluation package's `adapter/` directory. The evaluation data provide the deployment calibration. Retain the original Apache 2.0 notices for the [BF16 base](https://huggingface.co/unsloth/gpt-oss-20b-BF16) when using those weights. This adapter contains no base weights.
