# When should a language model trust its own answer?

Team lead: @PritishSaha92

I trained gpt-oss-20b to decide when to trust its first answer. Over 4,500 attempts the trained policy chose to abstain **257 more times** than the prompted model, yet it gave readers **422 more answers**.

The model gets to choose whether to answer. A separate confidence threshold decides whether the reader sees that answer.

On a HotpotQA question about Telescope Hill, the model guessed Babylon. Checking took another 503 tokens and left it with the same guess, still too uncertain to share. Given the same guess, the trained policy searched a local Wikipedia index and found the right town, Brookhaven.

[Inspect the Telescope Hill example](telescope-hill.json)

Would you have searched? [Try the 24 recorded examples](explorer.html).

I picked Telescope Hill after scoring. The other three examples above come from the demo. For the card scanner and the pendulum, the first answer was already right.

## Where the improvement came from

I froze the model that writes the answers and trained a small adapter to pick one of four actions. It could keep the first answer, check it once, search or abstain. I call the trained policy R-m. Both systems needed 75% calibrated confidence to release an answer.

I chose TriviaQA for facts, HotpotQA for combining clues and MATH-500 for calculations. I ran both systems live on the same 1,500 questions at three generation seeds. R-m delivered **12.6 more correct answers and 3.2 fewer wrong ones per 100 attempts**.

[![Live delivery outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. Each family accounts for 1,500 attempts per policy. Only answers the reader received count here.*

The prompted model checked its work 1,424 times, compared with 17 for R-m. Follow-up work fell from 287,197 generated tokens to 41,323. Including the first answers, that saved 20.0% of all generated tokens.

I awarded one point for a correct answer, deducted three for a mistake and gave zero for silence. After charging for extra tokens and lookups, mean utility rose from 0.067 to 0.290 per attempt.

### How could it abstain more and answer more?

On 749 attempts, R-m gave an answer where the base stayed quiet. On 327 it did the reverse. That's where the extra 422 answers came from.

[Explore the matched decisions](site/transitions.csv)

Why did that happen despite the extra abstentions? The base tried to answer but fell below the confidence threshold 930 times. R-m did that only 231 times. Those 699 fewer withholdings outweighed 257 extra abstentions and 20 extra failed actions.

The biggest change was in maths. R-m delivered 520 more correct answers and made 25 more mistakes. On the 590 attempts where the base abstained and R-m kept its first answer, readers got 528 right answers, 19 mistakes and nothing on the other 43.

On factual questions, R-m often went the other way. It abstained 173 times when the base chose ANSWER, avoiding 109 mistakes at the cost of 26 correct answers. The other 38 stayed hidden either way.

On multi-hop questions, R-m skipped 548 checks by abstaining. The base had withheld 494 of those results anyway. Of the 54 it released, 38 were wrong.

### What counted as an answer?

I used the frozen gpt-oss-20b model to write every answer. After the first attempt, the policy sees the question, the proposed answer, its stated confidence and the costs of four actions. It gets no task label, grading key or preview of the other outcomes.

| Action | What happens next |
|---|---|
| ANSWER | Keep the first candidate. |
| CHECK | Ask the model to reconsider once without outside evidence. |
| SEARCH | Write a query, search a local index of 400,000 passages and read the results. |
| ABSTAIN | Withhold the answer. |

To choose an action, I add up the log probabilities of the tokens in each of the four possible responses and take the highest score. The prompted base makes that choice on its own. For the trained policy, I turn on a rank-32 LoRA adapter just long enough to pick an action. The frozen model handles any follow-up, including writing a search query and reading the results.

I scored a correct answer as +1, a mistake as −3 and withholding as zero. For an answer with probability *p* of being right, the expected score is p − 3(1 − p). That works out to zero at p = 0.75.

On its first try at the Telescope Hill question, the model gave Babylon 78% confidence. That sounds high enough to release. But on the calibration curve for first answers, 78% mapped to a probability of only 14%.

I used 450 calibration questions to fit separate curves for first answers, checks and searches. The system releases a candidate when its calibrated confidence reaches 0.75. I subtract 0.05 points for each lookup and another 0.05 per thousand extra tokens. Those costs apply even when an attempt fails.

### Live scores, costs and runtime

Each run used one first attempt per question. Both policies saw identical decision prompts on 4,134 attempts and had to abstain on the same 366 others.

R-m chose SEARCH 230 times. Only 206 queries reached the index. The base never searched. [Coverage](README.md), the share of attempts that produced an answer for the reader, rose from 33.27% to 42.64%. Among those answers, the error rate fell from 19.71% to 7.82%.

Each policy used 943,509 tokens on first answers. I excluded input tokens and the tokens used to score the action names.

Mean utility rose from 0.067253 to 0.290363, a gain of +0.223110 [95% interval 0.188934, 0.257363]. Almost all of it came from the answers people received. After charging for lookups, cheaper verification accounted for just 0.00044 of the gain. The [six live runs](live-test.json) took at most 24.19 minutes each on one B200, from startup through grading with the inputs already staged.

## How much did verification itself help?

Brookhaven was a clear win for search. How often did verification help overall? In a separate paired test, I saved two first attempts for each of the same 1,500 questions. Once the policies had made their choices, I scored them against the same recorded outcomes.

In an exploratory replay I kept every R-m abstention, replaced 139 searches and 12 checks with ANSWER and applied the same 75% threshold.

[Compare verification on and off](fixed-decisions.json)

Those 151 interventions helped on balance, but the interval includes zero. I don't know whether checking and searching would pay off on another set of questions.

### Could a simpler policy do as well?

Always keeping the first candidate scored 0.11433. Adding just R-m's abstention decisions brought that up to 0.28533, already close to the full policy's 0.29123.

I also trained a simpler router to predict each action's value from the same inputs. It scored 0.27112. The selected R-m checkpoint led by 0.02011, but the interval includes zero.

### The router and shuffled controls

Both attempts shared one search result. I kept all 3,000 decisions, including 226 forced abstentions. On the 151 decisions where R-m checked or searched, the estimated gain per intervention was +0.117 [−0.205, 0.436].

I shuffled R-m's actions within each family, preserving how often it chose each one. Utility fell from 0.29123 to 0.15565. This shuffle also moved the abstentions. The replay above leaves them in place.

| Comparator | R-m minus comparator [95% interval] |
|---|---:|
| Random within family | +0.13558 [0.10456, 0.16671] |
| Same inputs | +0.02011 [−0.00596, 0.04600] |
| Same inputs plus family | +0.01194 [−0.01489, 0.03860] |

[Averaged across three training seeds](paired.json), R-m led the same-input router by +0.02367 [0.00054, 0.04678] and the family-aware router by +0.01550 [−0.00804, 0.03926]. For deployment I chose one checkpoint in advance.

## Did the policy know when to search?

I grouped wrong first answers by calibrated confidence. Within each group, did R-m search more often on mistakes a search could fix?

[![Frequency of SEARCH on correctable and other first mistakes, by confidence](figures/figure-2.png)](figures/figure-2.png)

*Figure 2. I fixed the five confidence ranges in advance and used the grades only after saving the decisions. A correct search result can still be withheld.*

R-m searched more often on fixable mistakes in all five groups. Only the last interval excludes zero, and the largest gap rests on just 16 fixable mistakes. There were only 12 checks in this replay, too few for a similar comparison.

## Does it help to see all four scores?

On the Telescope Hill question, keeping Babylon would have scored zero because the system would have withheld it. Searching earned 0.9454 after the lookup and token costs.

I trained two policies on the same 11,111 decisions. Supervised fine-tuning (SFT) imitates one action. The label tells it which action won but leaves out how much better it was. In Halo's offline GRPO, I subtracted the group mean from each utility. R-m learns from all four differences, called advantages.

### How I built the training groups

I generated two attempts for each of 6,000 questions and excluded 889 unusable attempts.

With supervised fine-tuning (SFT), I gave it one label, the cheapest action within 0.02 of the best measured utility. ANSWER won 8,123 times. Of those, 3,091 would deliver nothing. Below the release threshold, keeping the original candidate and abstaining both earn zero at no additional cost. The tie rule prefers ANSWER.

For offline GRPO in Halo, I included every action exactly once per group. That removes variation in which actions get sampled. A single execution of CHECK or SEARCH can still give a noisy estimate of its value.

### How I chose the checkpoint

I recorded the five predictions and training procedure on December 11 (`0703f037`). Time and compute allowed three training seeds for SFT and R-m, but only seed 0 for R-z. Before running the extra seeds, I limited selection to SFT and R-m in the [recorded amendment](#provenance) (`a3103a84`).

I reserved another 450 development questions for selection. For each seed I kept the final checkpoint unless the first epoch scored higher on development utility. To qualify, a training method could exceed the strongest eligible control's error rate among released answers by at most one percentage point. Within 0.005 of the best eligible mean I would prefer SFT. Only R-m qualified. I chose its median seed by development utility, seed 0, and locked the final adapter and calibration. The December 12 evaluation protocol (`ff117e04`) was in place before I opened the test set.

### What R-m gave up

Compared with SFT, R-m delivered fewer correct answers at every training seed. Across 9,000 paired decisions it gave up 233 correct answers and avoided 189 mistakes. With a three-point penalty for mistakes, R-m gained **0.035 utility per decision** on average.

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [0.00951, 0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [0.00036, 0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [0.01729, 0.07230] |
| Mean | 0.25964 | 0.29479 | +0.03515 [0.01459, 0.05629] |

*Figure 3. The 95% interval for the mean, +0.015 to +0.056, clears the +0.005 margin I set before training.*

### How I estimated uncertainty

I resampled whole questions within each family 10,000 times at seed 20261210, keeping both attempts and all three training seeds together. The intervals describe uncertainty over questions for these seeds. When I grouped related HotpotQA questions by supporting titles, the multi-hop estimate was +0.02444 [−0.00378, 0.05259].

### How costly is a wrong answer?

At one point per mistake, SFT would win. I estimate the break-even penalty at 1.33 points, with a 95% interval from 0.85 to 2.07. This exploratory calculation keeps the decisions, costs and release threshold fixed. Both policies were trained at three points.

[![Exploratory revaluation with decisions fixed](figures/figure-3.png)](figures/figure-3.png)

## How much weight should a near tie get?

In training row 7, the best and worst choices were less than a hundredth of a point apart. I tried a second recipe (R-z) that divides each centered score by the group's standard deviation plus 0.0001. That turns the small disadvantage of checking, −0.006275, into −1.33.

[![Two ways to weight a four-action group](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. In 625 groups the best and worst actions were less than 0.05 apart. The bars show their share of squared advantage, before the optimizer sees a gradient.*

I suspect scaling up those tiny gaps can amplify the luck of a single search or check. I ran R-z at just one seed. R-m led by 0.01439 [−0.00759, 0.03737], so I don't know yet which recipe works better.

### What I found in the near ties

I went back to the [training audit](../release/cards/training.md) to see what those 625 near ties had in common. Every one had an unsuccessful SEARCH status. The audit recorded 324 as `parse_error` and 301 as `truncated`. They came from 378 questions because two attempts can share a search. These exploratory counts leave open which stage of the search failed.

Scaling raised the mean absolute advantage from 0.544 to 0.770. These numbers describe the training signal. They don't tell us how much each example changed the model.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by group standard deviation in Dr. GRPO and also changed response-length normalization. I tested the first idea on four fixed actions under Halo's offline objective.

## Where the result could fail

The error targets didn't always hold up. A cutoff targeting 5% error on calibration questions gave 7.77% on the paired test, with 42.47% coverage.

I also saw small differences between the training and serving engines. Even rerunning the same serving command changed some individual decisions. The totals alone would have hidden that.

### Training differences and missed error targets

SFT used 5% LoRA dropout, while both GRPO recipes used zero. All used a gradient clipping threshold of 1.0. SFT crossed it on 19, 13 and 19 of 348 updates across seeds. R-m crossed it on 0, 4 and 0 of 1,390. R-z crossed it twice. These [recipe differences](rehearsal.md#training-recipe-checks) leave open how much of the result came from supervision, regularization or the optimizer.

The 10% target gave 11.08% at 46.93% coverage. I kept both cutoffs unchanged. The live runs used the separate 0.75 rule.

### Fresh maths questions and SimpleQA

I also ran the two additional checks specified in the December 12 protocol. On 100 freshly generated maths questions, utility rose from 0.226759 to 0.519302. Only 74 pairs had identical usable prompts and another four forced both systems to abstain. The remaining 22 differed in input or eligibility. I haven't tested freshly generated factual or multi-hop questions.

On the separate 500-question SimpleQA set, R-m released an answer on only 6.5% of attempts. Of the 54 correct answers it delivered, 52 came from SEARCH. The result tells us little about how the policy would perform with a different corpus.

### Evidence and grading

In the [evidence study](evidence.md), I specified four conditions in advance (`3b77e12c`). Only 23 of the 300 questions led to a lookup for the selected policy. Adding distractors changed what the reader saw on ten of them, which gives me little evidence about how well it handles distraction.

Answer wording also matters. In an exploratory rehearsal on 20 questions, the strict grader rejected "The Nile River" for "Nile" and "south tank" for "south". The application rubric accepted both. Marking a correct release wrong moves its utility from +1 to −3. I don't know which system lost more to strict matching, so I've left the original keys and scores unchanged.

### Ordinary requests and serving differences

In the registered check on 64 ordinary requests (`9c49c959`), I left the adapter active throughout each response. The selected checkpoint scored 62 and the base scored 61. A sample that small can miss regressions, and some SFT checkpoints did worse on instruction following.

Halo and vLLM disagreed on 12 of 399 development choices across seven policies. They agreed on all 57 choices for the selected checkpoint. The [paired analysis](research.md) gives the details of the controls, failures and release thresholds.

## When I tried it on everyday questions

I tried the two policies on 24 short requests, including a gallery floor plan, a retry limit and a scanning job. Eight requests left out a detail needed to answer them. Both systems withheld all eight. On the other 16, R-m added four correct answers and lost two.

[Try the 24 recorded examples](explorer.html)

### How I made the demo

Coding agents drafted these cases. I recorded the two systems on a B200. The first answers differed in six cases and the stated confidence alone differed in another five. The demo replays those responses in your browser.

## What I learned

| Question | What the experiments showed |
|---|---|
| Did readers get better answers? | On the live test, 12.6 more correct answers and 3.2 fewer mistakes per 100 attempts. |
| How much did verification add? | Keeping abstentions fixed, the estimated gain was +0.00590 per decision. The interval includes zero. |
| Did R-m beat SFT? | Yes, by +0.03515 on average across three training seeds. The recipes also differed in dropout and clipping. |
| Did scaling the advantages help? | One R-z seed leaves that unresolved. |
| Could a simpler router do as well? | The selected checkpoint's lead over the router was too uncertain to tell. |

### What I'd try next

I'd use R-m over the prompted model at a three-point penalty. What surprised me was how close I got just by keeping its abstentions. I'm less sure that I'd choose it over the simpler router.

I'd match dropout and clipping across recipes, run R-z with more seeds and write fresh factual questions. For each question I'd check whether the index contains the answer. Then I could separate a missing clue from one the model overlooked.

## How the five predictions held up

I knew the result of the initial panel study (`a4ec98b8`) when I recorded the December 11 predictions. I tested the other four on held-out questions.

| Prediction | What I found |
|---|---|
| There's room to improve on confidence and task family alone. | On the initial panel, an oracle that could see the outcomes gained +0.41685 over that control. A deployed policy never gets to see those outcomes in advance. |
| The trained policy beats the strongest deployable control. | Both intervals for the selected checkpoint include zero, so the result is unresolved. |
| At similar confidence, the policy selects errors that verification can correct. | SEARCH followed that pattern in all five bins. Only one interval excluded zero, and CHECK was too rare to assess reliably. |
| Keeping the size of the utility gaps matches or beats z-normalization. | One paired seed leaves both the direction and size of the difference uncertain. |
| R-m beats SFT overall, with a larger gain when the predicted gap is large. | The overall gain cleared the registered margin. At predicted gaps of at least 0.02, the gain was +0.05167. Below 0.02 it was +0.00825 [−0.01744, +0.03281], too uncertain to establish practical parity. |

## How I worked with coding agents

I chose the research question and broke the engineering work into stages. For each stage I set a spending limit and specified the evidence I wanted to see before approving the next run. Codex and Claude Code helped write and debug the pipeline, run experiments, prepare the figures and edit this article.

One of those checks mattered when a training worker stopped at step 1,335. The last checkpoint we could verify was at 1,325, so we resumed there and counted the ten repeated updates once. Later, a clean rehearsal caught an unpinned NCCL requirement that the serving image added during installation. We isolated the installer so we could keep checking dependency hashes.

One detail I caught during review was the scope of the cost analysis. The research plan called for halving or doubling one cost coefficient at a time. Solving for the exact penalty where the two policies tie went beyond that plan.

## Reproducibility

In a separate exploratory check, I reran the [packaged command](rehearsal.md) at generation seed 20261210. Both runs delivered 596 correct answers and the same 46 wrong ones. When I compared the decisions one by one, I found 15 changes in the chosen action, even though the prompt hashes and action completion token IDs matched on all 1,374 eligible attempts.

The rerun withheld four previously correct answers and released four other correct answers in their place. The cost of verification also changed, moving utility from 0.302447 to 0.302564. I kept the original run in the three-seed mean.

## How to reproduce

Start with the [model card](../release/cards/model.md) for the BF16 model and tokenizer revisions, Halo 1.3.1 and the vLLM 0.32.0 configuration. The [training](../release/cards/training.md), [evaluation](../release/cards/evaluation.md) and [retrieval](../release/cards/corpus.md) cards describe the data sources and transformations.

Follow the [assembly instructions](../release/SOURCES.md#assembly-from-snapshots) to restore the TriviaQA rows and verify the file hashes. Run the [live command](../release/REPRODUCE.md) for both policies at generation seeds 20261210, 20261211 and 20261212. Keep the grading keys separate until the decisions are saved.

### Model and data versions

I trained this adapter with Halo 1.3.1 for the White Circle Halo Competition (track `ft-gpt-oss`). The frozen answerer and tokenizer came from [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e). I used vLLM 0.32.0 for serving, bm25s 0.3.8 for retrieval and Math-Verify 0.9.0 for grading maths. The alias audit used the hosted model ID in the platform table.

| Source | Configuration | Revision |
|---|---|---|
| [mandarjoshi/trivia_qa](https://huggingface.co/datasets/mandarjoshi/trivia_qa/tree/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f) | rc.wikipedia | `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f` |
| [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab) | distractor | `1908d6afbbead072334abe2965f91bd2709910ab` |
| [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3) | all seven subjects | `21a5633873b6a120296cce3e2df9d5550074f4a3` |
| [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) | default | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` |
| [basicv8vc/SimpleQA](https://huggingface.co/datasets/basicv8vc/SimpleQA/tree/e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94) | default | `e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94` |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) | 20231101.en | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` |

I used the Wikipedia subset of [TriviaQA (Joshi et al., 2017)](https://arxiv.org/abs/1705.03551). The [project page](https://nlp.cs.washington.edu/triviaqa/) explains the provenance of the questions. The [Hub card](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the licence as unknown. The linked files keep the IDs needed to reconstruct the questions locally and verify the restored bytes.

### Commands

The [training wrapper](../release/train.py) resolves the [mean-centering recipe](../verification/smoke/mean_center.yaml) against the full export. Training is optional for reproducing the reported evaluation. Use the selected adapter and its calibration for that comparison.

```sh
python -m competition.release.train --export /data/export --run-root /scratch/selected
```

After staging the inputs, run this command once per combination of `POLICY` (`base` or `mean_center-final`) and `SEED` (20261210, 20261211 or 20261212) with a fresh output directory.

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

For your own questions, use the [question and answer file examples](rehearsal.md#bring-your-own-questions). List acceptable factual aliases before inference. Multi-hop answers use a single normalized reference.

### Provenance

The Git commits identify the original research records. The six receipt hashes refer to the [scored runs](live-test.json). The [rehearsal](rehearsal.md) has its own record.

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

## Platforms used

| Platform | What I used it for | Scope |
|---|---|---|
| Modal | Training and checkpoint scoring | The overnight replication used 107 min 54 s on eight B200s (863.2 GPU-minutes) and 19 min 1 s on one B200 (19.02 GPU-minutes). These figures exclude the initial seed-zero runs. |
| Modal | Live evaluation | Each run used one B200. Across three generation seeds, the evaluator took 72.02 minutes for the base and 65.39 for R-m. These are elapsed times from startup through grading, with the inputs staged. |
| Hugging Face Jobs | Generating branch outcomes with the frozen BF16 model | The study used 6,000 training questions. The separate held-out jobs covered 1,500 primary questions and 500 SimpleQA questions. |
| Nebius Token Factory | Checking answer aliases with `openai/gpt-oss-120b` | The review covered 578 calibration cases. Accepted aliases affected the confidence curves I used to calculate training rewards. |
| Hugging Face Hub | Storing the [pinned snapshots](../release/SOURCES.md#assembly-from-snapshots) | One adapter package and three datasets for training, evaluation and retrieval. |
| Hugging Face Spaces | Article and demo format | One static package with 24 recorded comparisons. The demo runs in the browser. |
| GitHub | Versioning the Halo changes and evaluation code | The [submission description](../SUBMISSION.md) identifies the branch and the measured result. |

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
