---
language:
- en
configs:
- config_name: sft
  data_files:
  - split: train
    path: export/sft.jsonl
  default: true
- config_name: grpo
  data_files:
  - split: train
    path: export/grpo.jsonl
- config_name: audit
  data_files:
  - split: train
    path: export/audit.jsonl
---
# Verification decisions for gpt-oss-20b

White Circle Halo Competition · Training dataset card

## When a correct answer earned −3

For a triangle with sides 8, 8 and 10, the median to the longest side is √39. The grader rejected `√39` against `\sqrt{39}`. It also rejected “Frankfurt am Main” for “Frankfurt” and “Monkey (a type of primate)” for “Monkey”. All three cleared the 0.75 release threshold, so ANSWER earned −3 and the training label was ABSTAIN.

An exploratory check of the 11,111 usable first answers found that the grader rejected all 43 containing √ and all 12 containing °. It rejected 1,000 of 1,165 answers with parentheses (85.8%) and 4,491 of 9,946 without (45.2%). These counts include genuine mistakes and maths notation. Among factual and multi-hop answers alone, the counts were 953 of 957 and 4,086 of 6,635.

After the initial 100-row review, a separate check compared 30 more rejected answers containing one of those symbols or a parenthetical expression with their questions and keys. Fifteen looked equivalent, 12 differed and three were uncertain. That sample tells us about the flagged rejections only. The original grades, rewards and labels are unchanged.

## Why 73.1% of the labels say ANSWER

ANSWER keeps the first candidate. The system still withholds it if calibrated confidence falls below 0.75. Of 11,111 SFT targets, 8,123 say ANSWER. In 5,032 of those rows the system would deliver a correct answer. In the other 3,091 it would deliver nothing.

On those 3,091 rows, ANSWER and ABSTAIN both earn zero and cost nothing. Neither CHECK nor SEARCH improves utility by more than the 0.02 tolerance. The tie rule picks ANSWER first. The separate 889 forced abstentions never enter training.

## Restore the TriviaQA rows first

Run these commands from the project checkout with Python and PyArrow. Start with an empty scratch directory. Set `LINKED` to the directory containing **both** the training snapshot’s `export/` and the evaluation snapshot’s `test/`. The two cards describe the same step. Run it once.

```sh
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download mandarjoshi/trivia_qa --type dataset --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f --include 'rc.wikipedia/*.parquet' --local-dir "${SCRATCH:?}/trivia"
python -m competition.release.restore_questions "${LINKED:?}" "$SCRATCH/trivia/rc.wikipedia" "$SCRATCH/restored"
```

The upstream download needed no credentials. All nine shards took about 160 seconds here (2.29 GB). Rebuilding from those files took another 7.53 seconds in a separate timed check. Allow about three minutes on a similar connection. The script checks six SHA-256 hashes against `competition/release/package-sha256.json`. Discard a partial output if any check fails. See `competition/release/SOURCES.md` for snapshot pins and assembly.

In each of the two linked training files, 3,789 factual rows store an upstream ID, a model candidate, confidence and supervision. Train on `restored/export/`, where the full prompts have been reconstructed.

## What went into training

I used 6,000 unique English questions, 2,000 per task family. I reused 450 panel questions at repeat zero. Each question has two first-answer slots. Of 12,000 slots, 11,111 permit a decision and 889 force abstention. Each eligible context produces one SFT example and one offline GRPO group.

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

## Integrity checks

The manifest SHA-256 is `14d4ff554624d88af90be2bdb05b12d889091211988f07fa637457d50fc0f535`. The provided preparation code validates the eligible populations and preserves deployed prompt prefixes on long rows. Keep forced abstentions in evaluation denominators.

## Package layout

After restoration, in `export/`, `sft.jsonl` contains prompt conversations ending in a single supervised action. There are 8,123 ANSWER, 1,669 SEARCH, 916 ABSTAIN and 403 CHECK labels. The matching `grpo.jsonl` contains the same contexts, four completions and their four rewards. `audit.jsonl` preserves all slots. Use `manifest.json` to validate alignment. The 889 forced abstentions are excluded from both training inputs. The 11 long inputs require the training reader's deployed prefix handling.

## Source notices

The [HotpotQA authors](https://hotpotqa.github.io/) distribute their questions and processed paragraphs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This project selects records, changes the format and adds task-specific annotations or retrieval indices. Preserve the attribution and share-alike terms on covered material. The [TriviaQA authors](https://nlp.cs.washington.edu/triviaqa/) disclaim ownership of the collected questions and documents. The [Hub metadata](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. No blanket license is asserted for third-party material.

Maths sources include [Hendrycks et al., MATH](https://github.com/hendrycks/math) and its subsets. Retain source notices. Rights in individual contest questions may vary.
