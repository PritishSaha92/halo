# When should a language model trust its own answer?

Team lead: @PritishSaha92

**For every 100 decisions, the trained policy delivered 12.6 more correct answers and 3.2 fewer wrong ones than the prompted base.** I used the same frozen gpt-oss-20b to write the answers for both policies. I changed how the system decides what to do with its first attempt.

One change stood out. Across 4,500 decisions, the prompted base checked its own work 1,424 times. The trained policy checked 17 times.

[Try 24 decisions](explorer.html) · [Inspect every live result](README.md) · [Reproduce the evaluation](../release/REPRODUCE.md)

*Which numbers count?* The headline comes from six live runs on 1,500 questions. I recorded five predictions in the December 11 freeze (`0703f037`). The amendment (`a3103a84`) limited selection to SFT and R-m. The December 12 protocol (`ff117e04`) fixed the live evaluation after selection and before test access. I’ve marked the analyses I added later as exploratory.

## 1. When a second look repeats the mistake

*Exploratory example from the paired test.*

One HotpotQA question asks which Suffolk County town contains the hamlet near Telescope Hill. The model guessed Babylon. The prompted policy asked it to check. Another 503 tokens later, it still said Babylon.

The trained policy chose SEARCH on the same first answer. One lookup and 92 generated tokens later, the reader returned Brookhaven. That matched the key. You can inspect [both decisions and the three answers](telescope-hill.json).

I picked this example after scoring. It shows why I wanted to price a check, even when it leaves the answer unchanged. To find out how often verification helped, I saved the outcome of every available action in a separate paired study.

## 2. What changed

*Registered training and selection procedure.*

First, gpt-oss proposes an answer and gives a confidence score. The policy sees the question, that proposal, its confidence and the cost of each option. It can keep the proposal (ANSWER), ask for another look (CHECK), consult a local index through a query writer and reader (SEARCH), or withhold the answer (ABSTAIN). It never sees the task label, the key or how any intervention will turn out. If the first attempt fails, the system must abstain. I count that decision too.

I trained a rank-32 LoRA adapter for this one choice. I score each action by summing the teacher-forced log probabilities of its entire completion and take the highest score. The adapter stays off when gpt-oss writes an answer, checks it, writes a query or reads evidence.

There’s one more decision before the user sees an answer. The candidate needs calibrated confidence of at least 0.75. I fitted three isotonic curves, one per answer-producing branch, on 450 calibration questions. I kept a separate 450 questions for model selection.

Why 0.75? A correct delivery earns 1, a wrong one costs 3 and silence earns zero. At probability p of being right, the expected delivery reward is 4p − 3. It reaches zero at 0.75. That calculation doesn’t guarantee a particular error rate. I also charge 0.05 per lookup and 0.05 per thousand extra generated tokens, even when a branch fails.

I used 6,000 training questions. Each had two first attempts and one shared SEARCH outcome. Of the 12,000 slots, 889 forced abstention. That left 11,111 decisions for training.

For supervised fine-tuning (SFT), I picked the cheapest action within 0.02 of the best observed utility. ANSWER won 8,123 times. On 3,091 of those rows, the release rule would still withhold the answer. ANSWER and ABSTAIN both earned zero at no extra cost, and the tie rule favored ANSWER.

For offline GRPO, each group lists all four actions and their measured utilities. Every action appears exactly once. A single run of CHECK or SEARCH can still be lucky or unlucky. R-m subtracts the mean utility of the four actions. R-z also divides by their sample standard deviation plus 0.0001. That changes both the relative weight of questions and the overall scale of the advantages.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by the group reward standard deviation in Dr. GRPO. They also changed response-length normalization. I tested the first idea on four fixed action utilities under Halo’s offline objective. Does the size of the gap between actions matter?

I ran SFT and R-m at training seeds 0, 1 and 2. I only had the time and compute for one R-z run, at seed 0. Before running the extra seeds I fixed the reduced selection rule. I kept the final checkpoint unless epoch one scored higher on development utility. Only R-m passed the development error gate against the family-aware supervised control. Its median seed by utility was 0. I locked that seed’s final adapter and calibration before opening test.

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

The prompted base never searched. I wanted to know how much of the gain a simpler supervised router could recover.

## 4. Was verification allocated well?

*Registered paired controls and matched-confidence analysis, predictions 2 and 3.*

To compare policies on identical evidence, I scored their actions against saved branch outcomes for two first answers per question. The live study above ran each chosen action from scratch. For the paired intervals I resampled whole questions 10,000 times within each family. I kept both slots, every policy and all paired seeds together. The intervals condition on the seeds I ran.

The selected adapter scored 0.29123. A supervised router using the same information scored 0.27112. Giving the router the task family raised that to 0.27929. The adapter’s leads were +0.02011 [−0.00596, +0.04600] and +0.01194 [−0.01489, +0.03860]. **I don’t know yet whether it beats either router.** Both intervals include zero.

I also assigned actions at random within each family while matching the trained policy’s action frequencies. That control scored 0.15565. Choosing where to act mattered.

[![Selection differences among initially wrong answers at similar confidence](figures/figure-2.png)](figures/figure-2.png)

I grouped wrong first answers into five confidence bins fixed before scoring. Within each bin, did the policy search more often when a search could rescue the answer? I used grades only after recording the decisions. The difference was positive in all five bins. Only the highest bin excluded zero, and the intervals are pointwise across several comparisons. The policy chose CHECK just 12 times in the paired population.

*Exploratory replacement check.* The selected policy chose CHECK or SEARCH on 151 of 3,000 paired decisions. I replaced those choices with ANSWER, kept all abstentions and applied the same release rule. That lost 34 correct deliveries and avoided three errors. After costs, the estimated value of intervening was +0.117 per intervention [−0.205, +0.436], or +0.00590 per decision overall. Most of the lead over the prompted base survived the replacement. I can’t tell from this sample how much the interventions themselves added.

## 5. What did reward information buy?

*Registered primary research contrast, prediction 5. Each row uses the same held-out questions and both first-answer slots.*

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [+0.00951, +0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [+0.00036, +0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [+0.01729, +0.07230] |
| Equal mean | 0.25964 | 0.29479 | **+0.03515 [+0.01459, +0.05629]** |

The paired mean clears the registered +0.005 margin. At every training seed, R-m delivered fewer correct answers and fewer wrong ones than SFT. Per 100 decisions it gave up 2.59 correct deliveries to avoid 2.10 errors. On development the gain was larger at +0.08928. On multi-hop questions alone, resampling connected title components gave +0.02444 [−0.00378, +0.05259].

*Registered cost sensitivity.* The [paired tables](paired.json) show what happens when I halve or double the token price or the lookup price separately, keeping the wrong-answer penalty at 3 and all decisions and releases fixed.

*Exploratory wrong-answer penalties.* I also tried pricing an error at 1.5 and 6. The paired mean advantage was +0.00365 and +0.09815 respectively. I kept every decision and the original 0.75 release threshold fixed.

[![Sensitivity of utility to the price of a wrong delivery](figures/figure-3.png)](figures/figure-3.png)

*Exploratory continuous revaluation and break-even estimate (Figure 3).* Including verification costs, the two policies break even when a wrong delivery costs about **1.33 correct answers** [0.85, 2.07]. This secondary analysis keeps decisions, training and the 0.75 rule fixed. Retraining under a different cost could change both policies.

[![Weight assigned to training groups with nearly tied outcomes](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. Registered diagnostic, prediction 4.* Mean centering gives more squared advantage to groups with more variable utilities. Z-normalization gives non-flat groups nearly equal weight when their standard deviation is large relative to 0.0001. Advantage energy measures reweighting. It tells me neither the gradient energy nor how much the model learned. I ran R-z at just one seed.

Only 625 of 11,111 groups had a maximum minus minimum utility below 0.05. They accounted for 0.000673% of total squared advantage under mean centering and 5.466% under z-normalization. Mean absolute advantage rose from 0.544 to 0.770 at the same learning rate. The actual optimizer step also depends on gradients, clipping and optimizer state.

*Exploratory hypothesis.* A single lucky CHECK or SEARCH can decide a near tie. Z-normalization may amplify that small difference. I don’t know how often repeating the branches would reverse their order. At seed 0, R-m led R-z by +0.01439 [−0.00759, +0.03737]. That leaves the comparison unresolved.

What else differed? SFT saw one label and used 5% LoRA dropout. GRPO saw four utilities and Halo disabled dropout. All runs used the same clipping threshold of 1.0. At seeds 0, 1 and 2, the pre-clip gradient norm exceeded it on **19, 13 and 19 of 348 SFT updates**. For R-m the counts were **0, 4 and 0 of 1,390**. R-z crossed it twice in 1,390 updates. The [optimizer checks](rehearsal.md#training-recipe-checks) compare the recipes I ran. They can’t isolate the contributions of supervision, regularization and optimizer choice.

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

*Registered risk targets.* The selected policy missed two targets on the [paired test](research.md#risk-and-coverage). At the 5% target it released 42.47% of answers and got 7.77% of those wrong. At the 10% target, coverage was 46.93% and error was 11.08%. I kept the cutoffs I had fitted on calibration data. The live headline uses the separate 0.75 rule.

*Prespecified secondary diagnostics.* The December 12 protocol specified fresh maths and the separate SimpleQA cohort. On 100 independently generated maths items, utility rose from 0.226759 to 0.519302. Only 74 cases had identical usable prompt hashes and another four forced both policies to abstain. This small end-to-end check leaves fresh factual and multi-hop questions open. On 500 SimpleQA items, the policy covered only 6.5% of slots. Normalized string matching can miss aliases.

*Prespecified evidence conditions, exploratory interpretation.* The sealed handoff (`3b77e12c`) named all four conditions. In the [evidence study](evidence.md), extra distractors changed rendered evidence on just ten of 300 questions. Generalizing from that small exposed group would be risky.

*Registered capability and serving checks.* The ordinary-prompt amendment (`9c49c959`) preceded real training. With the adapter active throughout 64 ordinary requests, the selected checkpoint scored 62 versus 61 for the base. That small check cannot exclude regressions. Some SFT checkpoints showed instruction-following drops. Halo and vLLM scoring disagreed on 12 of 399 real development choices across seven policies, including zero of 57 on the selected checkpoint. Reproduce with the pinned engine. The [full paired analysis](research.md) includes failures, additional controls and operating points.

*Different decision populations.* Live scoring uses one first answer per question at each of three generation seeds. The paired study compares training seeds using two saved first answers per question. Both slots share one SEARCH outcome. The same 1,500 questions recur. The studies cannot be pooled as independent observations.

*Exploratory grading check.* In the separate 20-question base rehearsal, "The Nile River" failed against "Nile" and "south tank" failed against "south". A correct release scored as wrong changes its utility from +1 to −3, a four-point loss. The bias in the comparison depends on each system's false-negative count. The illustrative application rubric accepts both variants. These two cases can’t tell me which system loses more from strict grading. I kept the grading keys and scores fixed.

## Applications and use of agents

*Exploratory application trial.* I used 24 [agent-designed examples](explorer.html) to look at everyday mistakes. In one, both systems correctly calculated that scanning 318 cards at 72 per hour takes 265 minutes. The base withheld the answer. R-m asked for a check and delivered it. In another, R-m withheld the correct unit of frequency, hertz, despite 99% stated confidence.

Four answerable cases improved and two worsened. Both systems withheld all eight underspecified cases. The first answer differed in six cases. In five more, only the stated confidence changed. These were written scenarios, separate from user traffic and the evaluation. The recordings used a B200. The browser replays them without inference, so its response time tells you nothing about model latency.

I came up with the research question, directed the engineering and made the decisions about what to train and how to evaluate it. I used Codex and Claude Code on the project. Agents helped implement the pipeline, test checkpoint recovery, reconcile receipts, build the figures and edit this article. One rehearsal caught the installer inheriting package constraints from the serving image. Isolating the offline client installation fixed it. The model and scoring rule stayed the same.

## Platforms used

**Modal** ran training and scoring. The overnight replication used 107 minutes 54 seconds on an eight-B200 node and 19 minutes 1 second on a single B200. The six live runs used one B200 each. **Nebius Token Factory** served `openai/gpt-oss-120b` for 578 calibration-only alias adjudications. Accepted aliases affected the fitted confidence curves and therefore training labels. Hugging Face Jobs ran the frozen gpt-oss-20b branch generator.

## Reproducibility

*Exploratory repeatability check.* I reran the [packaged command](rehearsal.md) at seed 20261210. I got the same totals, 596 correct and 46 wrong. All 1,374 eligible prompt hashes and action completion token IDs matched. Yet score differences changed 15 choices. Four correct answers disappeared and four others took their place. The same 46 decisions were wrong. Verification costs moved utility from 0.302447 to 0.302564. I kept the original run in the three-seed mean. Matching totals can hide different decisions.

## How to reproduce

The [model card](../release/cards/model.md) pins the BF16 model and tokenizer, Halo 1.3.1 and the vLLM 0.32.0 serving configuration. The [training](../release/cards/training.md), [evaluation](../release/cards/evaluation.md) and [retrieval](../release/cards/corpus.md) cards list source revisions and transformations. Follow the [snapshot and assembly instructions](../release/SOURCES.md#assembly-from-snapshots) to restore the TriviaQA rows and verify the file hashes. Run the [live command](../release/REPRODUCE.md) for each policy with generation seeds 20261210, 20261211 and 20261212. Keep grading keys separate until decisions are recorded.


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
