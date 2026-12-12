# What happens when the search results change?

I changed the search index for 150 factual and 150 multi-hop questions. The main constraint on this experiment was how rarely the policy used it. R-m reached the index on only 23 questions. When I added distractors, the reader saw different passages on just ten.

With distractors, utility fell by 0.02833 relative to the original index. The pointwise 95% interval fell just below zero. I tried several conditions, and with only ten questions exposed to this change I'd be cautious about generalizing the result.

I fixed both policies before changing the index. I kept the same two first attempts per question and resampled whole questions for the paired intervals. The exposure table counts questions. The other tables count decisions. A withheld answer can mean that the policy abstained, the first answer was unusable or a candidate fell below the release threshold. Failed attempts still count toward cost.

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

I held the original policy choices, first answers, checks and queries fixed. I reused the original result when the evidence was unchanged. When two decisions produced the same changed input, I ran the reader once per question and seed. That required 35 additional READ calls and 2,961 generated tokens. If both decisions chose SEARCH, I charged the lookup to each decision. The full index held 400,000 passages. Removal left 398,696, the conflict condition had 400,109 and the distractor condition had 401,498.

Removing the registered gold passages can leave other supporting evidence in the index. The conflict condition adds a synthetic copy in some cases, and titles can still contain the original answer. Distractors reuse shorter excerpts of existing articles. If the reader saw the same passages in two conditions, that comparison tells us little about its response to different evidence. Reader output can also vary across deployments at a fixed seed. I made no latency comparison here.
