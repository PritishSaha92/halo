---
language:
- en
configs:
- config_name: questions
  data_files:
  - split: test
    path: test/questions.jsonl
  default: true
- config_name: gold
  data_files:
  - split: test
    path: test/gold.jsonl
- config_name: fresh-questions
  data_files:
  - split: test
    path: fresh/questions.jsonl
- config_name: fresh-gold
  data_files:
  - split: test
    path: fresh/gold.jsonl
---
# English question answering with selective verification

White Circle Halo Competition · Evaluation dataset card

## Restore the TriviaQA rows first

Run these commands from the project checkout with Python and PyArrow. Start with an empty scratch directory. Set `LINKED` to the directory containing **both** the training snapshot’s `export/` and the evaluation snapshot’s `test/`. The two cards describe the same step. Run it once.

```sh
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download mandarjoshi/trivia_qa --type dataset --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f --include 'rc.wikipedia/*.parquet' --local-dir "${SCRATCH:?}/trivia"
python -m competition.release.restore_questions "${LINKED:?}" "$SCRATCH/trivia/rc.wikipedia" "$SCRATCH/restored"
```

The upstream download needed no credentials. All nine shards took about 160 seconds here (2.29 GB). Rebuilding from those files took another 7.53 seconds in a separate timed check. Allow about three minutes on a similar connection. The script checks six SHA-256 hashes against `competition/release/package-sha256.json`. Discard a partial output if any check fails. See `competition/release/SOURCES.md` for snapshot pins and assembly.

The 500 factual questions and their grading keys start as upstream IDs. Use `restored/test/` for the evaluation. Keep the original `fresh/` files and both calibration files from this snapshot.

The registered primary evaluation contains 1,500 distinct questions. Each family contributes 500. Use a separate file of grading keys, joined by question ID after model decisions and release. The reserved 500-question SimpleQA transfer cohort is reported separately. Neither cohort participates in fitting or selecting a policy.

| Task | Hub source | Input revision | Scoring |
|---|---|---|---|
| Factual | mandarjoshi/trivia_qa, rc.wikipedia | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` | Normalized answer aliases |
| Multi-hop | hotpotqa/hotpot_qa, distractor | `1908d6afbbead072334abe2965f91bd2709910ab` | Normalized exact match |
| Maths | HuggingFaceH4/MATH-500 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | Math-Verify 0.9.0 |
| Transfer | basicv8vc/SimpleQA | `e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94` | Separate transfer protocol |

Restored question records contain question ID, split, family and text. The policy sees the question, first answer, stated confidence, costs and action menu. The question files exclude grading keys, evidence labels and any precomputed policy outcomes. Split construction checks exact and near duplicates and keeps transitively linked HotpotQA supporting titles within a partition. Dataset construction cannot exclude all overlap with model pretraining.

The live evaluation uses one first answer per question, slot zero, and three matched generation seeds for both policies. Report each run and the mean utility per decision. A separate paired study keeps two first answers per question and all sampled interventions. Resample entire questions to account for dependence. Report answer coverage and released error together. Released error is undefined at zero coverage.

The index pools evidence pages from multiple splits. Retrieval performance on a fresh corpus can differ. Do not use held-out results to change retrieval, calibration, policy choice or scoring. Verify distribution rights, version pins and attribution for each source before publication.

## Package layout

Use the reconstructed `test/questions.jsonl` and `test/gold.jsonl` for the primary evaluation. `fresh/` contains a separate 100-item generated maths diagnostic. Replace both fresh files together to evaluate new questions. Keep the two policy calibration files at the package root. Add the separate model files under `adapter/` and the retrieval package under `retrieval/`. The separate SimpleQA study is summarized for context. This package contains no SimpleQA evaluation split.

## Source notices

The [HotpotQA authors](https://hotpotqa.github.io/) distribute their questions and processed paragraphs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This project selects records, changes the format and adds task-specific annotations or retrieval indices. Preserve the attribution and share-alike terms on covered material. The [TriviaQA authors](https://nlp.cs.washington.edu/triviaqa/) disclaim ownership of the collected questions and documents. The [Hub metadata](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. No blanket license is asserted for third-party material.

Maths sources include [Hendrycks et al., MATH](https://github.com/hendrycks/math) and its subsets. Retain source notices. Rights in individual contest questions may vary.
