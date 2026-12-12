# English question answering with selective verification

White Circle Halo Competition · Evaluation dataset card draft

The registered primary evaluation contains 1,500 distinct questions. Each family contributes 500. Use a separate file of grading keys, joined by question ID after model decisions and release. The reserved 500-question SimpleQA transfer cohort is reported separately. Neither cohort participates in fitting or selecting a policy.

| Task | Hub source | Input revision | Scoring |
|---|---|---|---|
| Factual | mandarjoshi/trivia_qa, rc.wikipedia | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` | Normalized answer aliases |
| Multi-hop | hotpotqa/hotpot_qa, distractor | `1908d6afbbead072334abe2965f91bd2709910ab` | Normalized exact match |
| Maths | HuggingFaceH4/MATH-500 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | Math-Verify 0.9.0 |
| Transfer | basicv8vc/SimpleQA | `e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94` | Separate transfer protocol |

Question records contain question ID, split, family and text. The policy sees the question, first answer, stated confidence, costs and action menu. The question files exclude grading keys, evidence labels and any precomputed policy outcomes. Split construction checks exact and near duplicates and keeps transitively linked HotpotQA supporting titles within a partition. Dataset construction cannot exclude all overlap with model pretraining.

The live evaluation uses one first answer per question, slot zero, and three matched generation seeds for both policies. Report each run and the mean utility per decision. A separate paired study keeps two first answers per question and all sampled interventions. Resample entire questions to account for dependence. Report answer coverage and released error together. Released error is undefined at zero coverage.

The index pools evidence pages from multiple splits. Retrieval performance on a fresh corpus can differ. Do not use held-out results to change retrieval, calibration, policy choice or scoring. Verify distribution rights, version pins and attribution for each source before publication.
