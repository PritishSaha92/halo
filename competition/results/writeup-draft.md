# When should a language model trust its own answer?

Team lead: @PritishSaha92

How often does asking a model to double-check its answer actually help?

I gave gpt-oss-20b a geography question from HotpotQA. It had to identify the town that contains a hamlet near Telescope Hill in Suffolk County. The model guessed Babylon. When I let it decide what to do next, it spent another 503 tokens checking its work and came back with the same answer. Its confidence was too low for the system to show that answer to the reader.

I trained a small adapter to make that decision. Given the same first attempt, it chose to search Wikipedia. After reading the evidence, the model changed its answer to Brookhaven, the correct town.

[Inspect the Telescope Hill example](telescope-hill.json)

I picked this example after scoring to show what a useful search looks like. Across 4,500 decisions, the bigger change was how rarely the trained policy asked the model to check its work. It did so 17 times, compared with 1,424 for the prompted base. Readers got **12.6 more correct answers and 3.2 fewer wrong ones** per 100 decisions.

That comparison left me with two questions. Did the adapter learn which answers were worth checking, or would a simpler rule have worked just as well? And when training it, did I need to show it how much better one choice was than the others?

## What reaches the reader

I used the frozen gpt-oss-20b model to write every answer. After the first attempt, the policy sees the question, the proposed answer, its stated confidence and the costs of four actions. It gets no task label, grading key or preview of the other outcomes.

| Action | What happens next |
|---|---|
| ANSWER | Keep the first candidate. |
| CHECK | Ask the model to reconsider once without outside evidence. |
| SEARCH | Write a query, search a local index of 400,000 passages and read the results. |
| ABSTAIN | Withhold the answer. |

To choose an action, I add up the log probabilities of the tokens in each of the four possible responses and take the highest score. The prompted base makes that choice on its own. For the trained policy, I turn on a rank-32 LoRA adapter just long enough to pick an action. The frozen model handles any follow-up, including writing a search query and reading the results.

I scored a correct answer as +1 and a mistake as −3. Withholding earns zero. If an answer has probability *p* of being right, releasing it is worth p − 3(1 − p) on average. At p = 0.75 those gains and losses cancel out.

On its first try at the Telescope Hill question, the model gave Babylon 78% confidence. That sounds high enough to release. But on the calibration curve for first answers, 78% mapped to a probability of only 14%.

I used 450 calibration questions to fit separate curves for first answers, checks and searches. The system releases a candidate when its calibrated confidence reaches 0.75. I subtract 0.05 points for each lookup and another 0.05 per thousand extra tokens. Those costs apply even when an attempt fails.

## Where the improvement came from

I chose TriviaQA to test whether the model could look up a missing fact and HotpotQA to test whether it could connect several pieces of evidence. MATH-500 gave it a reason to check a calculation even when looking up a Wikipedia passage might be of little use.

I ran each policy live on the same 1,500 questions at three generation seeds, with one first attempt per question. Both policies saw identical decision prompts on 4,134 attempts and had to abstain on the same 366 others.

[![Live delivery outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. Live evaluation. Each family accounts for 1,500 decisions per policy across seeds. A wrong answer counts only if the system delivered it.*

Maths accounted for 520 of the 567 additional correct answers. It also accounted for 25 more mistakes. The reduction in errors came from factual and multi-hop questions, where readers received 170 fewer wrong answers in total.

The trained policy, which I'll call R-m, chose SEARCH 230 times. Only 206 queries reached the index. The base never searched. [Coverage](README.md), the share of attempts that produced an answer for the reader, rose from 33.27% to 42.64%. Among those answers, the error rate fell from 19.71% to 7.82%.

Both systems generated 943,509 tokens on first answers. Verification took another 287,197 tokens for the base and 41,323 for R-m. Counting the first answers, R-m generated **20.0% fewer tokens overall**. I excluded input tokens and the tokens used to score the action names.

Mean utility rose from 0.067253 to 0.290363, a gain of +0.223110 [95% interval 0.188934, 0.257363]. Almost all of it came from the answers people received. After charging for lookups, cheaper verification accounted for just 0.00044 of the gain. The [six live runs](live-test.json) took at most 24.19 minutes each on one B200, from startup through grading with the inputs already staged.

## Did the policy know when to search?

To see whether R-m picked good questions to search on, I needed to know what a search would have found even when it chose another action. I saved two first attempts for each of the same 1,500 questions and recorded the outcomes of the available actions. Both attempts shared one search result. I kept all 3,000 decisions in the comparison, including 226 where an unusable first answer forced the system to abstain.

I first shuffled R-m's actions within each family, preserving how often it chose each one. Utility fell from 0.29123 to 0.15565. That tells me placement mattered, but the shuffle also moved the abstentions.

A stronger comparison is a supervised router trained to predict each action's value. Given the same information as R-m, it scored 0.27112. A router that also knew the family scored 0.27929. I don't know yet whether the selected adapter beats either router. Both intervals for the differences include zero.

| Comparator | R-m minus comparator [95% interval] |
|---|---:|
| Random within family | +0.13558 [0.10456, 0.16671] |
| Same inputs | +0.02011 [−0.00596, 0.04600] |
| Same inputs plus family | +0.01194 [−0.01489, 0.03860] |

The distinction between a single checkpoint and a training recipe matters here. [Averaged across three training seeds](paired.json), R-m led the same-input router by +0.02367 [0.00054, 0.04678] and the family-aware router by +0.01550 [−0.00804, 0.03926]. For deployment I had to choose one checkpoint in advance.

I then looked at mistakes the model made on its first try. For two wrong answers with similar calibrated confidence, was R-m more likely to search on the one it could fix? I used the five confidence ranges I'd specified in advance. Only after saving the policy decisions did I use the grades to see which searches had produced a correct candidate.

[![Frequency of SEARCH on correctable and other first mistakes, by confidence](figures/figure-2.png)](figures/figure-2.png)

*Figure 2. Registered paired analysis. In the lowest confidence range R-m searched on 10 of 150 errors it could correct and 24 of 466 it couldn't. A correct candidate can still be withheld.*

R-m searched more often on correctable mistakes in all five ranges. The largest difference rests on just 16 correctable errors in the 0.6–0.8 range. Only the highest range's interval narrowly excludes zero. Each interval covers one comparison, and I don't have enough CHECK decisions to draw the same plot reliably.

There's another way to ask how much verification helped. In an [exploratory replay](fixed-decisions.json) I kept every abstention and replaced the 139 searches and 12 checks with ANSWER. Those 151 interventions had added 34 correct deliveries and three wrong ones. After costs, the estimated gain was +0.117 per intervention [−0.205, 0.436]. Spread over all 3,000 decisions it was +0.00590 [−0.01027, 0.02194]. Both intervals include zero.

## What the policy learned from four outcomes

For each of 6,000 training questions I generated two first attempts. I excluded 889 unusable attempts from training, leaving 11,111 decisions. I tried two ways to teach the adapter from them.

With supervised fine-tuning (SFT), I gave it one label, the cheapest action within 0.02 of the best measured utility. ANSWER won 8,123 times. Of those, 3,091 would deliver nothing. Below the release threshold, keeping the original candidate and abstaining both earn zero at no additional cost. The tie rule prefers ANSWER.

With Halo's offline GRPO I supplied the four utilities. Every group contains each action once. That removes randomness in which actions enter a group, although the measured outcomes still depend on one execution of CHECK and SEARCH. R-m subtracts the group mean from each utility. The size of the gap survives.

### How I chose the checkpoint

I recorded the five predictions and training procedure on December 11 (`0703f037`). Time and compute allowed three training seeds for SFT and R-m, but only seed 0 for R-z. Before running the extra seeds, I limited selection to SFT and R-m in the [recorded amendment](#provenance) (`a3103a84`).

I reserved another 450 development questions for selection. For each seed I kept the final checkpoint unless the first epoch scored higher on development utility. To qualify, a training method could exceed the strongest eligible control's error rate among released answers by at most one percentage point. Within 0.005 of the best eligible mean I would prefer SFT. Only R-m qualified. I chose its median seed by development utility, seed 0, and locked the final adapter and calibration. The December 12 evaluation protocol (`ff117e04`) was in place before I opened the test set.

### What R-m gave up

R-m delivered more correct answers than the prompted base. Against SFT, the direction reversed at every training seed. Across 9,000 paired decisions, R-m gave up 233 correct answers to avoid 189 mistakes. At three points per mistake, avoiding those errors more than made up for the lost answers.

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [0.00951, 0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [0.00036, 0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [0.01729, 0.07230] |
| Mean | 0.25964 | 0.29479 | +0.03515 [0.01459, 0.05629] |

*Figure 3. Registered R-m minus SFT comparison. The lower end of the interval for the mean clears the +0.005 margin I set in advance.*

I resampled whole questions within each family 10,000 times at seed 20261210, keeping both attempts and all three training seeds together. The intervals describe uncertainty over questions for these seeds. When I grouped related HotpotQA questions by supporting titles, the multi-hop estimate was +0.02444 [−0.00378, 0.05259].

### If mistakes cost less

How much does that conclusion depend on the three-point penalty? With the decisions, verification costs and 0.75 release threshold fixed, the two policies broke even at **1.33 correct answers per error** [95% interval 0.85, 2.07]. This exploratory calculation tells us how the same answers would score under a different penalty. Training with that penalty could change the answers themselves.

[![Exploratory revaluation with decisions fixed](figures/figure-3.png)](figures/figure-3.png)

## How much weight should a near tie get?

In training row 7, keeping the first answer and abstaining both earned zero. Checking cost 0.00975 and searching cost 0.00415. Even the worst choice was less than a hundredth of a point behind the best. How much should the model learn from a question like that?

A second GRPO recipe, R-z, divides the centered utilities by the group's sample standard deviation plus 0.0001. Under mean centering the disadvantage of CHECK is −0.006275. After scaling it is about −1.33.

[![Two ways to weight a four-action group](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. The 625 groups whose best and worst utilities were less than 0.05 apart contributed 0.000673% of squared advantage under R-m and 5.466% under R-z. This measures weighting before gradients are computed.*

I went back to the [training audit](../release/cards/training.md) to see what those 625 near ties had in common. Every one had an unsuccessful SEARCH status. The audit recorded 324 as `parse_error` and 301 as `truncated`. They came from 378 questions because two attempts can share a search. These exploratory counts leave open which stage of the search failed.

Scaling also raised the mean absolute advantage from 0.544 to 0.770. I suspect it can amplify differences that would disappear if I ran the same check or search again. I haven't tested that hypothesis. I ran R-z at just one seed, and the R-m minus R-z difference was +0.01439 [−0.00759, 0.03737]. I don't know yet which recipe works better.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by group standard deviation in Dr. GRPO and also changed response-length normalization. I tested the first idea on four fixed actions under Halo's offline objective.

## Where the result could fail

SFT used 5% LoRA dropout, while both GRPO recipes used zero. All used a gradient clipping threshold of 1.0. SFT crossed it on 19, 13 and 19 of 348 updates across seeds. R-m crossed it on 0, 4 and 0 of 1,390. R-z crossed it twice. These [recipe differences](rehearsal.md#training-recipe-checks) leave open how much of the result came from supervision, regularization or the optimizer.

The policy also missed two error targets. On the paired test the cutoff fitted for 5% error gave 7.77% at 42.47% coverage. The 10% target gave 11.08% at 46.93% coverage. I kept both cutoffs unchanged. The live runs used the separate 0.75 rule.

### Fresh questions, evidence and ordinary requests

I also ran the two additional checks specified in the December 12 protocol. On 100 freshly generated maths questions, utility rose from 0.226759 to 0.519302. Only 74 pairs had identical usable prompts and another four forced both systems to abstain. The remaining 22 differed in input or eligibility. I haven't tested freshly generated factual or multi-hop questions.

On the separate 500-question SimpleQA set, R-m released an answer on only 6.5% of attempts. Of the 54 correct answers it delivered, 52 came from SEARCH. The result tells us little about how the policy would perform with a different corpus.

### Evidence and grading

In the [evidence study](evidence.md), I specified four conditions in advance (`3b77e12c`). Only 23 of the 300 questions led to a lookup for the selected policy. Adding distractors changed what the reader saw on ten of them, which gives me little evidence about how well it handles distraction.

Answer wording also matters. In an exploratory rehearsal on 20 questions, the strict grader rejected "The Nile River" for "Nile" and "south tank" for "south". The application rubric accepted both. Marking a correct release wrong moves its utility from +1 to −3. I don't know which system lost more to strict matching, so I've left the original keys and scores unchanged.

### Ordinary requests and serving differences

In the registered check on 64 ordinary requests (`9c49c959`), I left the adapter active throughout each response. The selected checkpoint scored 62 and the base scored 61. A sample that small can miss regressions, and some SFT checkpoints did worse on instruction following.

Halo and vLLM disagreed on 12 of 399 development choices across seven policies. They agreed on all 57 choices for the selected checkpoint. The [paired analysis](research.md) gives the details of the controls, failures and release thresholds.

## Try the recorded decisions

On a question about scanning 318 cards at 72 per hour, both systems worked out that it would take 265 minutes. The base withheld that answer. R-m asked for a check and delivered it. In another case R-m withheld "hertz", the right unit of frequency, despite 99% stated confidence.

[Try the 24 examples](explorer.html)

Coding agents drafted these cases. I recorded the two systems on a B200. R-m gained four correct deliveries and lost two on the answerable examples. Both withheld all eight underspecified answers. The first answers differed in six cases and the stated confidence alone differed in another five. The demo replays those responses in your browser.

## How I worked with coding agents

I chose the research question and broke the engineering work into stages. For each stage I set a spending limit and specified the evidence I wanted to see before approving the next run. Codex and Claude Code helped write and debug the pipeline, run experiments, prepare the figures and edit this article.

One of those checks mattered when a training worker stopped at step 1,335. The last checkpoint we could verify was at 1,325, so we resumed there and counted the ten repeated updates once. Later, a clean rehearsal caught an unpinned NCCL requirement that the serving image added during installation. We isolated the installer so we could keep checking dependency hashes.

One detail I caught during review was the scope of the cost analysis. The research plan called for halving or doubling one cost coefficient at a time. Solving for the exact penalty where the two policies tie went beyond that plan.

## What I'd try next

- Match dropout between SFT and R-m and measure how often each still hits the shared clipping threshold.
- Repeat R-z across paired seeds to see whether the difference in weighting changes the answers readers get.
- Generate fresh factual questions with acceptable aliases and known corpus coverage, so I can distinguish a bad search decision from missing evidence.

## How the five predictions held up

I knew the result of the initial panel study (`a4ec98b8`) when I recorded the December 11 predictions. I tested the other four on held-out questions.

| Prediction | What I found |
|---|---|
| There's room to improve on confidence and task family alone. | On the initial panel, an oracle that could see the outcomes gained +0.41685 over that control. A deployed policy never gets to see those outcomes in advance. |
| The trained policy beats the strongest deployable control. | Both intervals for the selected checkpoint include zero, so the result is unresolved. |
| At similar confidence, the policy selects errors that verification can correct. | SEARCH followed that pattern in all five bins. Only one interval excluded zero, and CHECK was too rare to assess reliably. |
| Keeping the size of the utility gaps matches or beats z-normalization. | One paired seed leaves both the direction and size of the difference uncertain. |
| R-m beats SFT overall, with a larger gain when the predicted gap is large. | The overall gain cleared the registered margin. At predicted gaps of at least 0.02, the gain was +0.05167. Below 0.02 it was +0.00825 [−0.01744, +0.03281], too uncertain to establish practical parity. |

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
