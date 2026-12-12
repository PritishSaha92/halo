# When should a language model trust its own answer?

Team lead: @PritishSaha92

**Across 1,500 questions and three generation seeds, a trained decision policy delivered 12.6 more correct answers and 3.2 fewer wrong ones per 100 decisions than the prompted base.** Both used the same frozen gpt-oss-20b to produce answers. The most striking change was how rarely the trained system asked the model to check its own work.

[Try 24 decisions](explorer.html) · [Inspect every live result](README.md) · [Reproduce the evaluation](../release/REPRODUCE.md)

*How to read the evidence.* The five research predictions are recorded in the December 11 freeze (`0703f037`). The paired-seed amendment (`a3103a84`) restricted selection to SFT and R-m. After selection, the December 12 protocol (`ff117e04`) specified the live evaluation before test access. Only the six live runs supply the headline score. Exploratory analyses below use fixed decisions and had no role in model selection.

## 1. A correct answer can still be lost

*Exploratory application examples.*

An archive scans 72 cards an hour. How long does it take to scan 318 cards? In one recorded example, both runs proposed 265 minutes. The prompted policy withheld the answer. The trained policy asked for a check and delivered it.

Another example ran the other way. The model identified hertz as the unit of frequency. The prompted policy delivered the answer. The trained policy withheld it despite a stated confidence of 99%.

These examples come from separate, agent-designed application scenarios. They illustrate two ways a decision can matter. A correct first answer can be lost, and a good decision can be expensive. The evaluation gives both consequences a price.

## 2. What changed

*Registered training and selection procedure.*

The frozen answerer makes one attempt and states its confidence. A policy sees the question, candidate, confidence, action menu and costs. It can keep the candidate (ANSWER), request a second look (CHECK), ask a frozen query writer and reader to use a local index (SEARCH), or withhold (ABSTAIN). The policy sees no grading key, task label or future branch result. A failed first answer forces abstention and stays in the denominator.

The only trained component is a rank-32 LoRA adapter for the decision. Each action is scored by summing teacher-forced log probabilities over its full completion. The highest score wins. The same unadapted model does the proposing, checking, querying and reading. A candidate from any branch must reach calibrated confidence 0.75 to be delivered. Three branch-specific isotonic curves were fitted on 450 calibration questions. Another 450 questions were reserved for selection.

A delivered correct answer earns 1. A wrong delivery costs 3. Withholding earns zero. Each executed lookup costs 0.05 and every thousand extra generated tokens cost 0.05, including the cost of unsuccessful attempts. If a calibrated probability is p, releasing a candidate has expected delivery reward 4p − 3. This explains the 0.75 threshold. It does not guarantee that observed errors will meet a particular target.

Training used 6,000 questions, two first attempts per question and one shared search outcome per question. There were 11,111 eligible contexts and 889 forced abstentions. Each offline GRPO group lists all four actions with measured utilities. This removes noise from sampling actions within a group. CHECK and SEARCH still depend on a single sampled execution of each branch. Hard-label SFT imitates the cheapest action within 0.02 of the best observed utility. When the release rule would withhold the first answer, ANSWER and ABSTAIN both earn zero at zero extra cost. The tie rule prefers ANSWER, so an ANSWER label can still lead to silence. Mean-centered offline GRPO (R-m) uses all four utilities, subtracting each group's mean. The z-normalized variant (R-z) also divides by the group's sample standard deviation plus 0.0001. This changes the relative weight of contexts and the overall scale of the advantages.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by the group reward standard deviation in Dr. GRPO. They also changed response-length normalization. Here R-m tests the first idea on four fixed action utilities under Halo's offline objective. The question is whether preserving the size of the utility gaps improves verification decisions. We make no claim to a new optimizer.

SFT and R-m each ran with training seeds 0, 1 and 2. Time and compute limited R-z to seed 0. The reduced selection rule was fixed before the additional seeds ran. Final checkpoints were kept unless epoch one had higher development utility. Only R-m passed the development error gate against the family-aware supervised control. Its median-utility seed was 0. The final adapter and calibration were locked before opening test.

## 3. Six live runs

*Registered deployment comparison under the December 12 protocol.*

[![Correct, wrong and withheld outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. The difference uses the original counts. Across 4,500 decisions, 295 wrong deliveries fell to 150, a reduction of 145, or 3.22 per 100. The bars round each rate separately.*

The live evaluation used 500 factual, 500 multi-hop and 500 maths questions. Each policy ran once per generation seed, with one first attempt per question. The 4,500 decisions per side therefore represent 1,500 unique questions. In each pair the eligible decision prompts matched by token hash. Both systems had 366 forced abstentions.

| Across three generation seeds | Prompted base | R-m |
|---|---:|---:|
| Correct deliveries | 1,202 | 1,769 |
| Wrong deliveries | 295 | 150 |
| Coverage | 33.27% | 42.64% |
| Error among deliveries | 19.71% | 7.82% |
| CHECK / SEARCH | 1,424 / 0 | 17 / 230 |
| Executed lookups | 0 | 206 |
| Extra generated tokens | 287,197 | 41,323 |
| Generated tokens including first answers | 1,230,706 | 984,832 |
| Sum of evaluator seconds | 4,321.17 | 3,923.60 |
| Mean utility | 0.067253 | 0.290363 |

The utility gain was **+0.223110** [95% interval +0.188934, +0.257363]. The policy used 85.6% fewer extra generated tokens. Including the initial answers brings the saving to 20.0%. These counts exclude input and teacher-forced scoring tokens. The slowest invocation took 24.19 minutes on one B200 with inputs staged. Time includes model startup and grading. Placement and artifact downloads are separate.

The prompted base checked 1,424 of 4,500 decisions and never searched. How much does training add over a supervised router?

## 4. Was verification allocated well?

*Registered paired controls and matched-confidence analysis, predictions 2 and 3.*

A separate experiment scored each policy on the same saved branch outcomes for two slots per question. This makes an action-for-action comparison possible. The live scores above come from fresh execution. All paired intervals below use 10,000 whole-question draws within family, with policies, slots and seeds kept together. Intervals condition on the seeds that ran.

The selected adapter scored 0.29123. A supervised value router with the same decision information scored 0.27112. Giving the router the task family raised its utility to 0.27929. The differences were +0.02011 [−0.00596, +0.04600] and +0.01194 [−0.01489, +0.03860]. Neither comparison establishes superiority. Assigning actions at random at the trained policy's within-family frequencies scored 0.15565. Where the policy acts matters.

[![Selection differences among initially wrong answers at similar confidence](figures/figure-2.png)](figures/figure-2.png)

For each wrong first answer, ask whether a particular intervention would rescue it. Within five predeclared confidence bins, compare how often the policy selected that intervention on rescuable and other errors. The saved grades entered only after decisions were recorded. SEARCH was more frequent on rescuable errors in all five bins, but only the highest bin excluded zero. These are pointwise intervals across multiple comparisons. CHECK was selected just 12 times on this population.

*Exploratory replacement and per-intervention estimates.* The selected policy intervened on 151 of 3,000 paired decisions. We replaced only CHECK and SEARCH with ANSWER, retained all abstentions and reapplied the same release rule. Compared with the recorded policy this would lose 34 correct deliveries and avoid three wrong ones. After costs, intervening was worth an estimated +0.117 per intervention [−0.205, +0.436], or +0.00590 averaged over all decisions. The observed advantage over the prompted base largely survives without interventions. The evidence for their incremental contribution remains uncertain.

## 5. What did reward information buy?

*Registered primary research contrast, prediction 5. Each row uses the same held-out questions and both first-answer slots.*

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [+0.00951, +0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [+0.00036, +0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [+0.01729, +0.07230] |
| Equal mean | 0.25964 | 0.29479 | **+0.03515 [+0.01459, +0.05629]** |

The paired mean clears the registered +0.005 practical margin. R-m delivered fewer correct answers **and** fewer wrong answers at every training seed. Per 100 decisions it gave up 2.59 correct deliveries to avoid 2.10 errors. The development gain was larger at +0.08928. On multi-hop alone, resampling connected title components gave +0.02444 [−0.00378, +0.05259].

*Registered cost sensitivity.* The [paired tables](paired.json) show what happens when we halve or double the token price or the lookup price separately, keeping the wrong-answer penalty at 3 and all decisions and releases fixed.

*Exploratory wrong-answer penalties.* The freeze specified changing one cost coefficient at a time without explicitly naming the wrong-answer penalty for this check. At penalties of 1.5 and 6, the paired mean advantage was +0.00365 and +0.09815 respectively. Both estimates use the same decisions and the original 0.75 release threshold.

[![Sensitivity of utility to the price of a wrong delivery](figures/figure-3.png)](figures/figure-3.png)

*Exploratory continuous revaluation and break-even estimate (Figure 3).* Including verification costs, the two policies break even when a wrong delivery costs about **1.33 correct answers** [0.85, 2.07]. This secondary analysis keeps decisions, training and the 0.75 rule fixed. Retraining under a different cost could change both policies.

[![Weight assigned to training groups with nearly tied outcomes](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. Registered diagnostic, prediction 4. Mean centering gives more squared advantage to contexts with more variable utilities. Z-normalization gives non-flat groups nearly equal weight when their standard deviation is large relative to 0.0001. These weights describe advantages alone. They do not measure gradient energy or learning. R-z ran at seed 0 only.*

Only 625 of 11,111 groups had a maximum minus minimum utility below 0.05. They accounted for 0.000673% of total squared advantage under mean centering and 5.466% under z-normalization. Mean absolute advantage rose from 0.544 to 0.770 at the same learning rate. The actual optimizer step also depends on gradients, clipping and optimizer state.

*Exploratory hypothesis.* When a single CHECK or SEARCH outcome decides a near tie, z-normalization may amplify a chance difference that mean centering leaves small. The data do not establish how frequently the rankings reverse on repetition. With R-z available only at seed 0, the R-m minus R-z utility difference of +0.01439 [−0.00759, +0.03737] remains unresolved.

SFT learned one hard label, with ANSWER comprising 8,123 of 11,111 targets. GRPO received all four utilities. The [recipe checks](rehearsal.md#training-recipe-checks) also showed a difference in regularization. SFT used 5% LoRA dropout. Halo disabled dropout for both offline GRPO variants. The paired result compares the complete recipes. It cannot separate the contributions of richer supervision, dropout and the optimizer.

## 6. Five predictions, including the misses

*Registered questions. The first result comes from the earlier panel protocol (`a4ec98b8`) and was known at the December 11 freeze. The remaining tests use held-out questions.*

| Prediction | Evidence |
|---|---|
| Room above confidence plus family | Supported on the original panel. An oracle with access to branch outcomes gained +0.41685. It cannot be deployed. |
| A trained policy beats the strongest deployable control | Unresolved. Both supervised-router intervals include zero. |
| At matched confidence, interventions target rescuable errors | Suggestive for SEARCH. Too few CHECK decisions for a reliable conclusion. |
| Preserving utility scale equals or improves on z-normalization | Unresolved on one paired seed. |
| R-m beats SFT overall, especially on larger predicted gaps | Overall gain supported. Above or at the predicted gap of 0.02 the estimate was +0.05167. Below it the estimate was +0.00825 [−0.01744, +0.03281]. Practical parity near ties remains unproven. |

## Where the result could fail

*Prespecified secondary diagnostics.* The December 12 protocol specified fresh maths and the separate SimpleQA cohort. On 100 independently generated maths items, utility rose from 0.226759 to 0.519302. Only 74 cases had identical usable prompt hashes and another four forced both policies to abstain. This small end-to-end check leaves fresh factual and multi-hop questions open. On 500 SimpleQA items, the policy covered only 6.5% of slots. Normalized string matching can miss aliases.

*Prespecified evidence conditions, exploratory interpretation.* The sealed handoff (`3b77e12c`) named all four conditions. In the [evidence study](evidence.md), extra distractors changed rendered evidence on just ten of 300 questions. Generalizing from that small exposed group would be risky.

*Registered capability and serving checks.* The ordinary-prompt amendment (`9c49c959`) preceded real training. With the adapter active throughout 64 ordinary requests, the selected checkpoint scored 62 versus 61 for the base. That small check cannot exclude regressions. Some SFT checkpoints showed instruction-following drops. Halo and vLLM scoring disagreed on 12 of 399 real development choices across seven policies, including zero of 57 on the selected checkpoint. Reproduce with the pinned engine. The [full paired analysis](research.md) includes failures, additional controls and operating points.

*Different decision populations.* Live scoring uses one first answer per question at each of three generation seeds. The paired study compares training seeds using two saved first answers per question. Both slots share one SEARCH outcome. The same 1,500 questions recur. The studies cannot be pooled as independent observations.

*Exploratory grading check.* In the separate 20-question base rehearsal, "The Nile River" failed against "Nile" and "south tank" failed against "south". A correct release scored as wrong changes its utility from +1 to −3, a four-point loss. The bias in the comparison depends on each system's false-negative count. These examples cannot establish its direction. We kept the grading keys and scores fixed.

## Applications and use of agents

*Exploratory application trial.* The recorded generations used an NVIDIA B200, the same GPU type as live evaluation. The browser demo runs a static replay with no inference. Its response time says nothing about serving latency. The [interactive examples](explorer.html) cover configuration, factual questions, arithmetic and requests with missing information. Four answerable cases improved and two worsened. Both systems withheld all eight underspecified cases. First answers differed in 11 examples. These are recorded trials on purpose-written prompts, separate from user traffic and the evaluation.

Coding agents helped build the data pipeline, test checkpoint recovery, reconcile independent receipts and prepare the visualizations. The decision rule was fixed before test. Failed launches and inconclusive comparisons stayed in the research record. One check caught an installer inheriting the serving image's package constraints. Isolating the offline client installation fixed the rehearsal without changing the model or the evaluation rule.

## Platforms used

**Modal** ran training and scoring. The overnight replication used 107 minutes 54 seconds on an eight-B200 node and 19 minutes 1 second on a single B200. The six live runs used one B200 each. **Nebius Token Factory** served `openai/gpt-oss-120b` for 578 calibration-only alias adjudications. Accepted aliases affected the fitted confidence curves and therefore training labels. Hugging Face Jobs ran the frozen gpt-oss-20b branch generator.

## Reproducibility

*Exploratory repeatability check.* A [separate run of the packaged command](rehearsal.md) at seed 20261210 returned 596 correct and 46 wrong, matching the original totals. All 1,374 eligible prompt hashes and action completion token IDs matched. Differences in the recorded action scores changed 15 choices. Four correct answers were newly withheld and four previously withheld answers were correctly released. The same 46 decisions were wrong. Utility changed from 0.302447 to 0.302564 because verification usage changed. This rerun checks reproducibility and is excluded from the three-seed mean. Exact action-level repeatability remains a limitation.

## How to reproduce

The [model card](../release/cards/model.md) pins the BF16 model and tokenizer, Halo 1.3.1 and the vLLM 0.32.0 serving configuration. The [training](../release/cards/training.md), [evaluation](../release/cards/evaluation.md) and [retrieval](../release/cards/corpus.md) cards list source revisions and transformations. Use the [four pinned snapshots and assembly instructions](../release/SOURCES.md#assembly-from-snapshots) and [live command](../release/REPRODUCE.md) for each policy with generation seeds 20261210, 20261211 and 20261212. Keep grading keys separate until decisions are recorded.


### Provenance

Git IDs identify the original research history. File digests verify exact bytes. The six receipt hashes below match the [scored run log](live-test.json). The [separate rehearsal](rehearsal.md) has its own hashes and never replaces a scored receipt.

| Record | Identifier | Value |
|---|---|---|
| Research freeze | Git commit | `0703f03744d306c3478b0e7f4cefec86eb54fd94` |
| Reduced selection design | Git commit | `a3103a847c008f3d172f5cbc5631314551208e54` |
| Selection lock | Git commit | `40c38238e4dd46cde48f259f560dd497d8141433` |
| Selection lock JSON | SHA-256 | `590f998d9248bed67207dd8e45d241edd1fccb0af7267563919143c3281caf05` |
| Held-out protocol | Git commit | `ff117e04c75ee07610698f228bf4cc53b4884b30` |
| R-m adapter weights | SHA-256 | `1a58114ce2223a9fdca9409ad0a752b9e197af92e5794ed81f4588ca23820aeb` |
| R-m calibration | SHA-256 | `5be9483bfd0b6b884e87ac481b40ea0355ddc12218f9f0525a57d98ccbdaba0b` |
| Base calibration | SHA-256 | `4165aafb52496910dfd6d54f821dde2c16907ae62b176e80f5f8a0a58d5aa6a3` |
| Base 20261210 receipt | SHA-256 | `dedbab0d220f4e435bd23e4ae66a14e4f0e330eb7c83055dfc9cc9c17ed07b4e` |
| R-m 20261210 receipt | SHA-256 | `f0e7d333ec51e8ee017962c481c22c1697a9d0d9288de240502d718aa6a76b67` |
| Base 20261211 receipt | SHA-256 | `6f556f3bf5e33a24df0055f5fc34bdc8ac4f821b378881c71dead7a2bf3ba25f` |
| R-m 20261211 receipt | SHA-256 | `5442f195fd2ea263e9ad75b7e5d0dced9ae2a9e0fa72819313302c982e457684` |
| Base 20261212 receipt | SHA-256 | `188258284b6d43c9ef71ec9f224679640711fcf8337fd45892923e831e2ffb32` |
| R-m 20261212 receipt | SHA-256 | `cab49fd174b1d58412084fa13e24c7b5702f947798d00d842f098b0ca6b2a78c` |

## Cite this

```bibtex
@misc{saha2026trust,
  author = {Saha, Pritish},
  title  = {When Should a Language Model Trust Its Own Answer?},
  year   = {2026},
  note   = {White Circle Halo Competition, {GPT-OSS} post-training track}
}
```

*Licence.* The original text and figures in this write-up are covered by the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) under [section 6.2 of the Competition Terms](https://whitecircle.com/halo/competition/terms.md). Halo modifications follow the [Halo License](https://github.com/whitecircle/halo/blob/main/LICENSE). Third-party materials retain their own licences, and the trained model follows the base model's licence.
