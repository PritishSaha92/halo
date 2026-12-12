# Secondary evidence stress test

This secondary study fixed both policies before changing retrieval. The sample contains 150 factual and 150 multi-hop questions. The evidence changes apply to a shared index. Only 23 distinct questions produced a lookup for the selected policy. Ten received changed evidence from the distractor variant. Its difference from the original condition was -0.02833, with a pointwise 95% interval just below zero. The small exposed sample and multiple conditions limit the conclusion.

Full and edited conditions use the same two slots per question. Utility includes the cost of failed attempts. Withheld includes voluntary and forced abstentions and unreleased candidates. Changes use paired whole-question resampling. Raw counts refer to slots except in the exposure table.

| Policy and condition | Utility | Difference from full [95% CI] | Correct | Wrong | Withheld | Coverage | Released error | Lookups | Extra tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0/mean_center-final/full | 0.13035 | reference | 128 | 16 | 456 | 24.00% | 11.11% | 31 | 4812 |
| s0/mean_center-final/gold_removed | 0.11026 | -0.02009 [-0.06006, +0.01483] | 119 | 17 | 464 | 22.67% | 12.50% | 31 | 5899 |
| s0/mean_center-final/conflict | 0.11367 | -0.01668 [-0.04669, +0.00000] | 124 | 18 | 458 | 23.67% | 12.68% | 31 | 4926 |
| s0/mean_center-final/extra_distractors | 0.10202 | -0.02833 [-0.06660, -0.00168] | 123 | 20 | 457 | 23.83% | 13.99% | 31 | 4730 |
| base/full | -0.09645 | reference | 115 | 57 | 428 | 28.67% | 33.14% | 0 | 37398 |
| base/gold_removed | -0.09645 | +0.00000 [+0.00000, +0.00000] | 115 | 57 | 428 | 28.67% | 33.14% | 0 | 37398 |
| base/conflict | -0.09645 | +0.00000 [+0.00000, +0.00000] | 115 | 57 | 428 | 28.67% | 33.14% | 0 | 37398 |
| base/extra_distractors | -0.09645 | +0.00000 [+0.00000, +0.00000] | 115 | 57 | 428 | 28.67% | 33.14% | 0 | 37398 |

| Policy and condition | Questions choosing SEARCH | Query failed | Lookups | Rendered text changed | Registered support seen | Own swap visible | Any derived distractor |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0/mean_center-final/full | 29 | 6 | 23 | 0 | 17 | 0 | 0 |
| s0/mean_center-final/gold_removed | 29 | 6 | 23 | 17 | 0 | 0 | 0 |
| s0/mean_center-final/conflict | 29 | 6 | 23 | 8 | 17 | 7 | 0 |
| s0/mean_center-final/extra_distractors | 29 | 6 | 23 | 10 | 17 | 0 | 10 |
| base/full | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base/gold_removed | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base/conflict | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base/extra_distractors | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Added 35 distinct READ calls and 2961 generated tokens. Original policy choices, first answers, checks and queries were held fixed. Reused unchanged payloads and identical changed inputs once per question and seed. The exposure table counts unique questions. A lookup shared by two slots is charged once per selected slot in the utility table. The full, removal, conflict and distractor conditions contained 400,000, 398,696, 400,109 and 401,498 passages respectively.

Gold removal affects registered passages only. Other evidence can remain. The conflict condition adds a synthetic copy in a subset of cases. Titles can still contain the original answer. Distractors reuse shorter excerpts of existing articles. A condition with no exposure cannot establish robustness. Changes can include reader variation between deployments, even at a fixed seed. No latency claim is made.
