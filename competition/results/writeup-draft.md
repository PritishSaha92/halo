# When should a language model trust its own answer?

Team lead: @PritishSaha92

When gpt-oss-20b gets a question wrong, asking it to check its work can give you the same wrong answer twice. I wanted to see whether it could learn when to check, when to look for evidence and when to leave a question unanswered.

I trained a small adapter to make that decision. The same frozen model wrote the answers in both versions of the system. In the baseline I prompted it to choose an action. In the trained version I turned the adapter on for that choice alone.

I compared the two policies on 1,500 questions at three generation seeds. The trained system delivered **12.6 more correct answers and 3.2 fewer wrong answers per 100 decisions** than the prompted base. Over 4,500 decisions the base asked for a check 1,424 times, compared with 17 for the trained policy.

[Try the demo](explorer.html) · [See the six live runs](README.md) · [Reproduce the evaluation](../release/REPRODUCE.md)

## The cost of checking an answer

On a HotpotQA question about Telescope Hill, the model named Babylon as the town containing a nearby hamlet in Suffolk County. The prompted policy asked the model to reconsider, which used another 503 tokens without changing the answer. The trained policy searched the local index instead and got the correct answer, Brookhaven, with one lookup and 92 generated tokens.

I chose [this example](telescope-hill.json) after scoring. In a live run I see only the outcome of the action the policy takes. To compare all four choices on exactly the same first attempt, I ran a separate paired study and saved each action's outcome.

The six live runs supply the headline numbers. The paired study uses the same 1,500 questions, so the two sets of results aren't independent.

## How I trained the policy

The policy sees the question, the proposed answer, the model's stated confidence and the cost of each action. I used four possible actions.

| Action | What happens |
|---|---|
| ANSWER | Keep the first answer as the candidate for release. |
| CHECK | Ask the same model to review its answer once. |
| SEARCH | Have the model write a query, retrieve passages from a local index and read them to produce a candidate. |
| ABSTAIN | Withhold the answer. |

The policy has no access to the grading key, the task label or the outcomes of the other actions. I trained a rank-32 LoRA adapter to score the four action names. For each action I summed the teacher-forced log probabilities of its full completion and took the highest score. I switched the adapter off for every other step, including writing queries and reading evidence.

### When an answer reaches the user

I assigned one point to a correct answer, a penalty of three points to a wrong answer and zero to withholding. If the chance of being right is *p*, releasing an answer has an expected reward of *4p − 3*, which breaks even at 0.75. Each lookup costs 0.05, as does every thousand extra generated tokens. Failed attempts count toward those costs.

I used 450 calibration questions to fit three isotonic curves, one each for first answers, checks and searches. Each curve maps the model's stated confidence to an estimate of how often that kind of answer is right. The system releases a candidate only if its calibrated confidence reaches 0.75. I reserved another 450 questions for model selection.

The distinction between choosing ANSWER and releasing an answer matters when reading the training data. Of the 8,123 supervised examples labelled ANSWER, **3,091 would result in no answer reaching the user**. On those examples the first answer falls below the threshold, so ANSWER and ABSTAIN both earn zero at no additional cost. The tie rule favors ANSWER.

### What each training method saw

For each of 6,000 training questions, I generated two first answers and shared one search outcome between them. In 889 of the 12,000 attempts there was no usable first answer, so the system had to abstain. That left 11,111 decisions for training. I kept forced abstentions in the evaluation counts.

For supervised fine-tuning (SFT), I gave the model one label per decision. I picked the cheapest action within 0.02 of the best observed utility. For offline GRPO, I gave it the measured utilities of all four actions. Each action appears exactly once in a group, so there's no randomness in which actions enter the group. The utilities still depend on a single execution of CHECK and SEARCH.

I compared two ways of using those utilities. The mean-centered version, **R-m**, subtracts the group mean from each utility. The normalized version, **R-z**, also divides by the group's sample standard deviation plus 0.0001. When the four outcomes are close, that division can give a small difference considerably more weight.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by the group reward standard deviation in Dr. GRPO and also changed response-length normalization. I tested the first of those ideas on four fixed action utilities under Halo's offline objective.

### How I chose the checkpoint

I recorded the five predictions and training procedure on December 11 (`0703f037`). Time and compute allowed three training seeds for SFT and R-m, but only seed 0 for R-z. Before running the extra seeds, I limited selection to SFT and R-m in the [recorded amendment](#provenance) (`a3103a84`).

For each seed I kept the final checkpoint unless the first epoch scored higher on development utility. To qualify, a training method could exceed the strongest eligible control's error rate among released answers by at most one percentage point. Only R-m qualified. I chose its median seed by development utility, seed 0, and locked the final adapter and calibration. The December 12 evaluation protocol (`ff117e04`) was in place before I opened the test set.

## Results from the six live runs

I chose TriviaQA to test whether the model could look up a missing fact and HotpotQA to test whether it could connect several pieces of evidence. MATH-500 gave it a reason to check a calculation even when a Wikipedia lookup might be of little use. Each live run covered 500 questions from each family, with one first answer per question. Across the three generation seeds, the two policies received identical prompts on all 4,134 usable attempts, as verified by token hashes. Both had to abstain on the same 366 remaining attempts.

[![Correct, wrong and withheld outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. Across 4,500 decisions per policy, wrong answers fell from 295 to 150. I calculated the reduction of 3.22 per 100 from the counts before rounding the two bars.*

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

Mean utility increased by **0.223110** [95% interval +0.188934, +0.257363]. The trained policy spent 85.6% fewer tokens on verification. Since both systems also generated 943,509 tokens for their first answers, the saving across all generated tokens was 20.0%. These totals exclude the input tokens and the tokens used to score the four actions.

The slowest run took 24.19 minutes on one B200. I timed model startup through grading with the inputs already staged. The clock excluded placement and downloads.

## How much did the choice of questions matter?

The prompted base never searched, even though it had access to the same index as R-m. For the second and third registered predictions I compared R-m with simpler policies that could also use search. I scored each policy on two saved first attempts per question, for 3,000 decisions in all.

The selected adapter scored 0.29123. A supervised router that used the same information scored 0.27112, and a router that also knew the task family scored 0.27929. The estimated differences in favor of R-m were +0.02011 [−0.00596, +0.04600] and +0.01194 [−0.01489, +0.03860]. Both intervals include zero, so I don't know yet whether the adapter improves on either router.

When I assigned actions at random within each family while matching R-m's action frequencies, utility fell to 0.15565. R-m did better than that random allocation, but the comparison alone can't tell me whether the gain came from choosing when to verify or when to abstain.

[![Selection differences among initially wrong answers at similar confidence](figures/figure-2.png)](figures/figure-2.png)

*Figure 2. Each bin compares the search rate on wrong first answers that a search could correct with the rate on other wrong first answers at similar confidence.*

I fixed the five confidence bins in advance and saved the decisions before using the grades to identify which errors a search could correct. In all five bins, R-m searched more frequently on the errors it could correct. Only the interval for the highest bin excluded zero. The intervals apply to each bin separately, so the evidence for this pattern is limited.

### What if the policy kept its abstentions and skipped verification?

In an exploratory analysis, I replaced the 151 CHECK and SEARCH choices with ANSWER and kept the original release rule. The policy would have delivered 34 fewer correct answers and three fewer wrong ones. After costs, the estimated benefit of verification was +0.117 per intervention [−0.205, +0.436], or +0.00590 averaged over all 3,000 decisions.

Most of the advantage over the prompted base survived that change. I can't tell from this sample how much checking alone contributed, since R-m chose CHECK just 12 times in the paired study.

## Learning from all four outcomes

I had a different reason for comparing R-m with SFT. Both trained on the same first attempts, but SFT saw only which action to imitate. The fifth registered prediction was that the policy trained on all four utilities would do better, particularly when the predicted gap between actions was large.

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [+0.00951, +0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [+0.00036, +0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [+0.01729, +0.07230] |
| Equal mean | 0.25964 | 0.29479 | **+0.03515 [+0.01459, +0.05629]** |

The lower end of the interval for the paired mean clears the +0.005 margin I set in advance. The gain was smaller than the +0.08928 I saw on development. At all three training seeds, R-m delivered fewer correct answers as well as fewer wrong ones than SFT. On average, it gave up 2.59 correct answers per 100 decisions to avoid 2.10 errors.

For the paired intervals I drew 10,000 bootstrap samples of whole questions within each family, keeping both first attempts, all policies and all paired training seeds together. These intervals describe uncertainty over questions for the seeds I ran. When I grouped multi-hop questions by connected supporting titles and resampled those groups, the estimated gain on that family was +0.02444 [−0.00378, +0.05259].

### How the price of an error changes the comparison

My [registered cost check](paired.json) varied the token and lookup prices one at a time, halving or doubling each while keeping the penalty for a wrong answer at 3.

[![Sensitivity of utility to the price of a wrong delivery](figures/figure-3.png)](figures/figure-3.png)

*Figure 3. In an exploratory calculation, the two policies broke even when a wrong answer cost about **1.33 correct answers** [0.85, 2.07], including the cost of verification.*

I calculated that point by changing the value assigned to each recorded error. At a penalty of 1.5, R-m led SFT by +0.00365. At 6, the difference was +0.09815. Both policies had trained with a penalty of 3, and I kept their decisions and the 0.75 release threshold fixed. Training for a different cost could change which actions either policy chooses.

### How normalization changed the weight of close calls

[![Weight assigned to training groups with nearly tied outcomes](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. For the fourth registered prediction, I measured the share of total squared advantage assigned to groups whose highest and lowest utilities differed by less than 0.05. This measures the weight assigned to the advantages. It doesn't tell us how large the gradients were or how much the model learned.*

Only 625 of the 11,111 training groups met that definition. Under mean centering, those groups accounted for 0.000673% of total squared advantage. Under z-normalization they accounted for 5.466%. Dividing by the standard deviation gives non-flat groups nearly equal weight when the standard deviation is large relative to 0.0001. It also raised the mean absolute advantage from 0.544 to 0.770 at the same learning rate.

My hypothesis is that a single unusually good or bad CHECK or SEARCH outcome can reverse the order of two closely matched actions. Normalization would give that difference more weight. I don't know yet how frequently that happens. This explanation is exploratory. With only one R-z run, the seed-0 difference of +0.01439 [−0.00759, +0.03737] leaves the comparison unresolved.

### Other differences between the training runs

SFT used 5% LoRA dropout, while Halo disabled dropout for both GRPO variants. All seven runs used the same gradient clipping threshold of 1.0. The [optimizer records](rehearsal.md#training-recipe-checks) show how often the global gradient norm exceeded it.

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| SFT | 19 of 348 | 13 of 348 | 19 of 348 |
| R-m | 0 of 1,390 | 4 of 1,390 | 0 of 1,390 |
| R-z | 2 of 1,390 | No run | No run |

I can compare the two recipes I ran, but I can't tell how much of the difference came from the extra supervision, the regularization or the optimizer.

## How the five predictions held up

I knew the result of the initial panel study (`a4ec98b8`) when I recorded the December 11 predictions. I tested the other four on held-out questions.

| Prediction | What I found |
|---|---|
| There's room to improve on confidence and task family alone. | On the initial panel, an oracle that could see the outcomes gained +0.41685 over that control. A deployed policy never gets to see those outcomes in advance. |
| The trained policy beats the strongest deployable control. | Both comparisons with supervised routers include zero, so the result is unresolved. |
| At similar confidence, the policy selects errors that verification can correct. | SEARCH followed that pattern in all five bins. Only one interval excluded zero, and CHECK was too rare to assess reliably. |
| Keeping the size of the utility gaps matches or beats z-normalization. | One paired seed leaves both the direction and size of the difference uncertain. |
| R-m beats SFT overall, with a larger gain when the predicted gap is large. | The overall gain cleared the registered margin. At predicted gaps of at least 0.02, the gain was +0.05167. Below 0.02 it was +0.00825 [−0.01744, +0.03281], too uncertain to establish practical parity. |

## Where the result could fail

### Error rates on new questions

The selected policy missed two [registered error targets](research.md#risk-and-coverage) on the paired test. The cutoff fitted for a 5% target gave 42.47% coverage and 7.77% error among released answers. At the 10% target, coverage was 46.93% and error was 11.08%. I kept the original cutoffs for both. The live runs used the separate 0.75 release rule.

I also ran the two additional checks specified in the December 12 protocol. On 100 freshly generated maths questions, utility rose from 0.226759 to 0.519302. Only 74 pairs had identical usable prompts and another four forced both systems to abstain. The remaining 22 differed in input or eligibility. I haven't tested freshly generated factual or multi-hop questions.

On the separate 500-question SimpleQA set, R-m released an answer on only 6.5% of attempts. Of the 54 correct answers it delivered, 52 came from SEARCH. The result tells us little about how the policy would perform with a different corpus.

### Evidence and grading

In the [evidence study](evidence.md), I specified four conditions in advance (`3b77e12c`). Only 23 of the 300 questions led to a lookup for the selected policy. Adding distractors changed what the reader saw on ten of them, which gives me little evidence about how well it handles distraction.

Answer wording also matters. In an exploratory rehearsal on 20 questions, the strict grader rejected "The Nile River" for "Nile" and "south tank" for "south". The application rubric accepted both. Marking a correct release wrong moves its utility from +1 to −3. I don't know which system lost more to strict matching, so I've left the original keys and scores unchanged.

### Ordinary requests and serving differences

In the registered check on 64 ordinary requests (`9c49c959`), I left the adapter active throughout each response. The selected checkpoint scored 62 and the base scored 61. A sample that small can miss regressions, and some SFT checkpoints did worse on instruction following.

Halo and vLLM disagreed on 12 of 399 development choices across seven policies. They agreed on all 57 choices for the selected checkpoint. The [paired analysis](research.md) gives the details of the controls, failures and release thresholds.

## Trying the policy on ordinary questions

The [demo](explorer.html) replays 24 examples that coding agents drafted for this exploratory trial. In one, both systems worked out that scanning 318 cards at 72 per hour takes 265 minutes. The base withheld that answer, while R-m requested a check and released it. On another question R-m withheld "hertz", the correct unit of frequency, even though the model had stated 99% confidence.

Compared with the base, R-m got four more of the answerable cases right and lost two that the base had answered correctly. Both systems withheld all eight answers when the question lacked enough information. In six cases the two systems started with different answers. In another five, the answers matched but the confidence scores differed.

These were written examples, separate from the test set and from user traffic. I recorded the responses on a B200. The browser displays the recordings without running the model, so the demo won't tell you how long inference takes.

## How I worked with coding agents

I came up with the research question and directed the engineering in stages. For each stage I specified the inputs, the comparison I wanted and the checks that had to pass before the next step. For example, before opening the test set I required a record tying the selected adapter to its training seed, checkpoint and calibration. That gave me a way to trace the reported scores back to the exact weights used in each run.

Codex and Claude Code helped implement the pipeline, test recovery from interrupted runs, check the saved records against each other, prepare figures and edit this article. I decided which experiments to run, what to train and how to evaluate it.

## Platforms used

| Platform | What I used it for | Scope |
|---|---|---|
| Modal | Training and checkpoint scoring | The overnight replication used 107 min 54 s on eight B200s (863.2 GPU-minutes) and 19 min 1 s on one B200 (19.02 GPU-minutes). These figures exclude the initial seed-zero runs. |
| Modal | Live evaluation | Each run used one B200. Across three generation seeds, the evaluator took 72.02 minutes for the base and 65.39 for R-m. These are elapsed times from startup through grading, with the inputs staged. |
| Hugging Face Jobs | Generating branch outcomes with the frozen BF16 model | The study used 6,000 training questions. The separate held-out jobs covered 1,500 primary questions and 500 SimpleQA questions. |
| Nebius Token Factory | Checking answer aliases with `openai/gpt-oss-120b` | The review covered 578 calibration cases. Accepted aliases affected the confidence curves I used to calculate training rewards. |
| Hugging Face Hub | Storing the [pinned snapshots](../release/SOURCES.md#assembly-from-snapshots) | One adapter package and three datasets for training, evaluation and retrieval. |
| GitHub | Versioning the Halo changes and evaluation code | The [submission description](../SUBMISSION.md) identifies the branch and the measured result. |

## Reproducibility

In a separate exploratory check, I reran the [packaged command](rehearsal.md) at generation seed 20261210. Both runs delivered 596 correct answers and the same 46 wrong ones. When I compared the decisions one by one, I found 15 changes in the chosen action, even though the prompt hashes and action completion token IDs matched on all 1,374 eligible attempts.

The rerun withheld four previously correct answers and released four other correct answers in their place. The cost of verification also changed, moving utility from 0.302447 to 0.302564. I kept the original run in the three-seed mean.

## How to reproduce

Start with the [model card](../release/cards/model.md) for the BF16 model and tokenizer revisions, Halo 1.3.1 and the vLLM 0.32.0 configuration. The [training](../release/cards/training.md), [evaluation](../release/cards/evaluation.md) and [retrieval](../release/cards/corpus.md) cards describe the data sources and transformations.

Follow the [assembly instructions](../release/SOURCES.md#assembly-from-snapshots) to restore the TriviaQA rows and verify the file hashes. Run the [live command](../release/REPRODUCE.md) for both policies at generation seeds 20261210, 20261211 and 20261212. Keep the grading keys separate until the decisions are saved.

### Model and data versions

I trained this adapter with Halo 1.3.1 for the White Circle Halo Competition. The frozen answerer and tokenizer came from [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e). I used vLLM 0.32.0 for serving, bm25s 0.3.8 for retrieval and Math-Verify 0.9.0 for grading maths. The alias audit used the hosted model ID in the platform table.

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
