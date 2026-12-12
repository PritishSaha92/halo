# Verification decisions for gpt-oss-20b

White Circle Halo Competition · Training dataset card

The training population has 6,000 unique English questions, 2,000 per task family. It includes 450 reused panel questions at repeat zero. Each question has two first-answer slots. Of 12,000 slots, 11,111 permit a decision and 889 force abstention. Each eligible context produces one SFT example and one offline GRPO group.

## Sources

| Family | Hub dataset and configuration | Revision |
|---|---|---|
| Factual | mandarjoshi/trivia_qa, rc.wikipedia | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` |
| Multi-hop | hotpotqa/hotpot_qa, distractor | `1908d6afbbead072334abe2965f91bd2709910ab` |
| Maths | EleutherAI/hendrycks_math, levels 2–5, seven subjects | `21a5633873b6a120296cce3e2df9d5550074f4a3` |

Training excludes MATH-500 and the SimpleQA transfer set. Exact and near-duplicate filtering and supporting-title groups limit cross-split leakage. The public release must retain the applicable source attributions and redistribution terms.

## How the labels were constructed

The frozen gpt-oss-20b BF16 model generated each first answer, a review of each usable answer and a question-only query shared across slots. A successful lookup supplied up to five passages, at most 1,500 evidence tokens, to one reading call. A failed intervention keeps its measured cost. TriviaQA uses normalized alias matching, HotpotQA uses normalized exact match and maths uses Math-Verify. Nebius served gpt-oss-120b for a separate calibration-only alias review. Its 104 accepted cases out of 578 corrected 183 physical answers on 64 questions and indirectly affected training rewards through three confidence curves.

The four candidate rewards follow the order ANSWER, CHECK, SEARCH, ABSTAIN. A correct release earns 1, a wrong release earns −3, and withholding earns zero delivery reward. Deduct 0.05 per thousand incremental generated tokens and 0.05 per executed search. SFT chooses the cheapest action within 0.02 of the best observed utility, resolving ties with the registered rule. Utilities describe individual sampled outcomes and can vary across executions.

## Files

Use the exported SFT conversations, four-completion GRPO groups, audit and verification manifest together. The manifest SHA-256 is `14d4ff554624d88af90be2bdb05b12d889091211988f07fa637457d50fc0f535`. The provided preparation code validates the eligible populations and preserves deployed prompt prefixes on long rows. Keep forced abstentions in evaluation denominators.

## Package layout

In `export/`, `sft.jsonl` contains prompt conversations ending in a single supervised action. There are 8,123 ANSWER, 1,669 SEARCH, 916 ABSTAIN and 403 CHECK labels. The matching `grpo.jsonl` contains the same contexts, four completions and their four rewards. `audit.jsonl` preserves all slots. Use `manifest.json` to validate alignment. The 889 forced abstentions are excluded from both training inputs. The 11 long inputs require the training reader's deployed prefix handling.

## Source notices

The [HotpotQA authors](https://hotpotqa.github.io/) distribute their questions and processed paragraphs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This project selects records, changes the format and adds task-specific annotations or retrieval indices. Preserve the attribution and share-alike terms on covered material. The [TriviaQA authors](https://nlp.cs.washington.edu/triviaqa/) disclaim ownership of the collected questions and documents. The [Hub metadata](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. No blanket license is asserted for third-party material.

Maths sources include [Hendrycks et al., MATH](https://github.com/hendrycks/math) and its subsets. Retain source notices. Rights in individual contest questions may vary.
