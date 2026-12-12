# When should a language model trust its own answer?

Team lead: @PritishSaha92

I kept gpt-oss-20b frozen and trained a small adapter to make one decision after the model answered a question. Should it keep the first answer, check it, search a local Wikipedia index or abstain?

Across 4,500 attempts, the trained policy chose to abstain **257 more times** than the prompted model, yet it delivered **422 more answers**.

On a HotpotQA question about Telescope Hill, the prompted model spent 503 tokens checking its first guess, Babylon, only to give the same answer again. Neither attempt cleared the confidence threshold. Given the same guess, the trained policy looked up Telescope Hill and found the right town, Brookhaven.

[Inspect the Telescope Hill example](telescope-hill.json)

[Try the 24 recorded examples](explorer.html) to see how often you'd make the same call.

I picked Telescope Hill after scoring and paraphrased the question here. For a case where the trained policy withheld a correct answer, try the pendulum question in the demo.

## Where the improvement came from

Choosing ANSWER doesn't guarantee that anyone sees it. I only showed an answer if its calibrated confidence reached 75%. The prompted model fell short of that threshold much more often.

I chose TriviaQA for factual recall, [HotpotQA](https://arxiv.org/abs/1809.09600) for combining clues and MATH-500 for calculations. I ran both policies live on the same 1,500 questions at three generation seeds. Per 100 attempts, the trained policy (R-m) delivered **12.6 more correct answers and 3.2 fewer wrong ones**.

[![Live delivery outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. Each family accounts for 1,500 attempts per policy. Only answers the reader received count here.*

The prompted model checked its work 1,424 times. R-m checked just 17 times. That helped cut the number of tokens spent on follow-up work from 287,197 to 41,323. Counting the first answers too, R-m used 20.0% fewer generated tokens.

I awarded one point for a correct answer, deducted three for a mistake and gave zero for silence. After charging for extra tokens and lookups, mean utility rose from 0.067 to 0.290 per attempt.

### Where did the extra 422 answers come from?

I matched the policies question by question at each seed. On 749 attempts only R-m gave the reader an answer. On 327 only the prompted model did.

[Explore the matched decisions](site/transitions.csv)

The prompted model fell short of the release threshold 930 times, compared with 231 for R-m. That left room for 699 more answers. Subtract the 257 extra abstentions and 20 extra failed actions, and you get 422.

Maths contributed 520 of the 567 extra correct answers. It was also where R-m made 25 more mistakes. On 590 maths attempts the prompted model abstained and R-m kept the first answer. Readers got 528 correct answers, 19 mistakes and no answer on the other 43.

On factual questions, R-m often went the other way. It abstained 173 times when the base chose ANSWER, avoiding 109 mistakes at the cost of 26 correct answers. The other 38 stayed hidden either way.

On multi-hop questions, R-m abstained 548 times when the prompted model chose to check. Of those checks, 494 never led to a visible answer. Of the 54 answers that made it through, 38 were wrong.

### What counted as an answer?

I used the frozen gpt-oss-20b model to write every answer. After the first attempt, the policy sees the question, the proposed answer, its stated confidence and the costs of four actions. It gets no task label, grading key or preview of the other outcomes.

| Action | What happens next |
|---|---|
| ANSWER | Keep the first candidate. |
| CHECK | Ask the model to reconsider once without outside evidence. |
| SEARCH | Write a query, search a local index of 400,000 passages and read the results. |
| ABSTAIN | Withhold the answer. |

I score each of the four action names by adding the log probabilities of its tokens. The action with the highest score wins. The only time I turn on the trained rank-32 [LoRA adapter](https://arxiv.org/abs/2106.09685) is for that choice. The same frozen model writes the initial answer, reconsiders it or writes a query and reads the results.

I scored a correct answer as +1, a mistake as −3 and withholding as zero. For an answer with probability *p* of being right, the expected score is p − 3(1 − p). That works out to zero at p = 0.75.

Babylon is a good example of why I calibrated the scores. The model said it was 78% confident. Among first answers, that mapped to an estimated 14% chance of being right.

I used 450 calibration questions to fit separate curves for first answers, checks and searches. The system releases a candidate when its calibrated confidence reaches 0.75. I subtract 0.05 points for each lookup and another 0.05 per thousand extra tokens. Those costs apply even when an attempt fails.

### Live scores, costs and runtime

Each run used one first attempt per question. Both policies saw identical decision prompts on 4,134 attempts and had to abstain on the same 366 others.

R-m chose SEARCH 230 times. Only 206 queries reached the index. The base never searched. [Coverage](README.md), the share of attempts that produced an answer for the reader, rose from 33.27% to 42.64%. Among those answers, the error rate fell from 19.71% to 7.82%.

Each policy used 943,509 tokens on first answers. I excluded input tokens and the tokens used to score the action names.

Mean utility rose from 0.067253 to 0.290363, a gain of +0.223110 [95% interval 0.188934, 0.257363]. Almost all of it came from the answers people received. After charging for lookups, cheaper verification accounted for just 0.00044 of the gain. The [six live runs](live-test.json) took at most 24.19 minutes each on one B200, from startup through grading with the inputs already staged.

## How much did verification itself help?

Brookhaven was one clear win for search. But how often would keeping the first answer have worked just as well? For this comparison I used a separate paired test with two first attempts on each of the same 1,500 questions. I saved the policies' choices before scoring them against the same recorded outcomes.

In an exploratory replay I left every abstention alone. I changed the 139 searches and 12 checks to ANSWER and applied the same 75% threshold.

[Compare verification on and off](fixed-decisions.json)

Those 151 checks and searches added 34 correct answers and three mistakes. After costs, the gain averaged 0.00590 points over all 3,000 decisions. The interval includes zero, so I can't tell whether that small gain would hold up on new questions.

### Could a simpler policy do as well?

Keeping the first answer whenever possible scored 0.11433. Once I let R-m decide when to abstain, the score rose to 0.28533. That's already close to the full policy's 0.29123.

I also trained a smaller router to predict the value of each action from the same inputs. It scored 0.27112. The selected R-m checkpoint led by 0.02011, but the interval includes zero.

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

I grouped wrong first answers by calibrated confidence. Within each group, was R-m more likely to search on questions where a lookup could fix the mistake?

[![Frequency of SEARCH on correctable and other first mistakes, by confidence](figures/figure-2.png)](figures/figure-2.png)

*Figure 2. I fixed the five confidence ranges in advance and used the grades only after saving the decisions. A correct search result can still be withheld.*

R-m searched more often on fixable mistakes in all five groups. Only the last interval excludes zero, and the largest gap rests on just 16 fixable mistakes. There were only 12 checks in this replay, too few for a similar comparison.

## What does a single training label leave out?

On the Telescope Hill question, keeping Babylon would have scored zero because the system would have withheld it. Searching earned 0.9454 after the lookup and token costs.

I trained two policies on the same 11,111 decisions. In supervised fine-tuning (SFT), the model learns which action to imitate. It gets the same label whether the chosen action won by a tenth of a point or a full point. For R-m I used Halo's offline [GRPO](https://arxiv.org/abs/2402.03300) trainer. I subtracted the group's mean utility from each action's score and trained on the four differences, called advantages.

[CoBRA](https://arxiv.org/abs/2609.00967) estimates how much a tool helps by comparing outcomes with and without it. [When Should LLMs Search?](https://arxiv.org/abs/2607.05752) uses paired runs to teach search routing, and [AWA-RL](https://arxiv.org/abs/2607.10738) adjusts the reward for abstaining as a search agent learns. I started one step later, with an answer already on the page, and compared all four choices at fixed prices.

### How I built the training groups

I started with two first answers for each of 6,000 questions. That gave me 12,000 attempts, of which 889 were unusable.

For SFT I picked the cheapest action within 0.02 of the best measured utility. That rule explains why ANSWER was the label on 8,123 examples even though 3,091 of those answers never reached the reader. Below the release threshold, ANSWER and ABSTAIN both earn zero and cost nothing. My tie rule prefers ANSWER.

Each GRPO group contains all four actions exactly once. There's no randomness in which actions enter a group, but I only ran each check or search once. How much it helped on that one try can depend on luck.

### How I chose the checkpoint

I recorded the five predictions and training procedure on December 11 (`0703f037`). Time and compute allowed three training seeds for SFT and R-m, but only seed 0 for R-z. Before running the extra seeds, I limited selection to SFT and R-m in the [recorded amendment](#provenance) (`a3103a84`).

I used a separate set of 450 development questions to choose the checkpoint. For each seed I kept the final checkpoint unless the first epoch scored higher. I allowed at most one percentage point more error among released answers than the strongest eligible control. If both methods qualified and their mean utilities were within 0.005, I'd take SFT.

Only R-m qualified. I chose the seed with the median development utility (seed 0) and locked the final adapter and its calibration. I recorded the December 12 evaluation protocol (`ff117e04`) before opening the test set.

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

At one point per mistake, SFT comes out ahead. The two policies break even at an estimated 1.33 points, with a 95% interval from 0.85 to 2.07. For this exploratory calculation I varied the penalty on the same recorded decisions. I trained both policies with a three-point penalty. I left the 75% threshold and the costs of lookups and tokens alone.

[![Exploratory revaluation with decisions fixed](figures/figure-3.png)](figures/figure-3.png)

## How much weight should a near tie get?

In training row 7, the best and worst choices were less than a hundredth of a point apart. I tried a second recipe (R-z) that divides each centered score by the group's standard deviation plus 0.0001. That turns the small disadvantage of checking, −0.006275, into −1.33.

[![Two ways to weight a four-action group](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. In 625 groups the best and worst actions were less than 0.05 apart. The bars show how much of the total squared advantage came from these groups. They tell us nothing directly about the size of the gradients.*

I suspect that scaling up a near tie can give too much weight to differences that would disappear on a second try. I don't know yet whether that hurts performance. At the one seed where I ran both recipes, R-m led R-z by 0.01439 [−0.00759, 0.03737].

### What I found in the near ties

I went back to the [training audit](../release/cards/training.md) to see what those 625 near ties had in common. Every one had an unsuccessful SEARCH status. The audit recorded 324 as `parse_error` and 301 as `truncated`. They came from 378 questions because two attempts can share a search. These exploratory counts leave open which stage of the search failed.

Scaling also changed the overall size of the signal. The mean absolute advantage rose from 0.544 to 0.770, even though I used the same learning rate.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by group standard deviation in Dr. GRPO and also changed response-length normalization. I tested the first idea on four fixed actions under Halo's offline objective.

## Where the result could fail

The error targets I set on the calibration questions didn't always carry over to test. At the cutoff I chose for 5% error, R-m answered 42.47% of the paired attempts and got 7.77% of those answers wrong.

When I reran one evaluation, four correct answers disappeared and four others took their place. I would have missed that if I'd checked only the totals.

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

## Would I trust it on everyday questions?

I tried 24 short requests, including a question about a gallery floor plan and another about how a scheduler counts retries. Eight left out information needed to answer. Both systems withheld all eight. On the other 16, the prompted model got 11 right and R-m got 13. R-m picked up four the prompted model missed and lost two it got right.

[Try the 24 recorded examples](explorer.html)

### How I made the demo

I ran each policy separately on a B200 using questions drafted by coding agents. The first answers differed in six cases. In five more, only the confidence differed. The demo replays those runs locally, so you can compare the choices without a GPU.

## What I learned

| Question | What the experiments showed |
|---|---|
| Did readers get better answers? | On the live test, 12.6 more correct answers and 3.2 fewer mistakes per 100 attempts. |
| How much did verification add? | Keeping abstentions fixed, the estimated gain was +0.00590 per decision. The interval includes zero. |
| Did R-m beat SFT? | Yes, by +0.03515 on average across three training seeds. The recipes also differed in dropout and clipping. |
| Did scaling the advantages help? | One R-z seed leaves that unresolved. |
| Could a simpler router do as well? | The selected checkpoint's lead over the router was too uncertain to tell. |

### What I'd try next

At three points per mistake, I'd use R-m over the prompted model. The part I'd want to understand better is how close I got by keeping just its abstentions. If a smaller router can make those calls as well, I'd rather use that.

I'd first match dropout and check how often clipping still differs between recipes. I'd also run R-z at the other two seeds. For fresh factual questions, I'd check whether the index contains the answer so I could tell a missing clue from one the model overlooked.

## How the five predictions held up

I knew the result of the initial panel study (`a4ec98b8`) when I recorded the December 11 predictions. I tested the other four on held-out questions.

| Prediction | What I found |
|---|---|
| There's room to improve on confidence and task family alone. | On the initial panel, an oracle that could see the outcomes gained +0.41685 over that control. A deployed policy never gets to see those outcomes in advance. |
| The trained policy beats the strongest deployable control. | Both intervals for the selected checkpoint include zero, so the result is unresolved. |
| At similar confidence, the policy selects errors that verification can correct. | SEARCH followed that pattern in all five bins. Only one interval excluded zero, and CHECK was too rare to assess reliably. |
| Keeping the size of the utility gaps matches or beats z-normalization. | One paired seed leaves both the direction and size of the difference uncertain. |
| R-m beats SFT overall, with a larger gain when the predicted gap is large. | The overall gain cleared the registered margin. At predicted gaps of at least 0.02, the gain was +0.05167. Below 0.02 it was +0.00825 [−0.01744, +0.03281], too uncertain to establish practical parity. |

## How I ran the project

I came up with the research question and designed the pipeline. I wanted to isolate the decision to verify, so I kept the model that writes answers frozen and switched the adapter on only when it had to choose an action.

I split the engineering into modules for data and retrieval, branch generation, training and evaluation. I assigned Codex and Claude Code specific tasks within each module. They helped implement and debug the code, run experiments and prepare figures. I set the compute budgets and decided what to check before approving each run.

One check came from seven long maths prompts in the first training export. The SFT reader had to keep exactly the same prompt tokens as the scorer. Before approving training, I asked for a replay in the actual Halo image. The reader loaded all 11,111 examples in the [full export](../release/cards/training.md), including all 11 long maths prompts.

When a worker stopped at step 1,335, the last checkpoint with a verified optimizer state was at 1,325. Resuming there meant repeating ten updates, which I counted once. A later rehearsal in a clean environment caught an unpinned NCCL dependency. Isolating the installer let me keep the hash checks in place.

My original plan specified halving or doubling one cost at a time. Solving for the exact break-even penalty went beyond that plan, so I marked it exploratory.

I wrote this article and used the agents to edit the wording and style as I went.

## Reproducibility

I reran the [packaged command](rehearsal.md) at generation seed 20261210 as an exploratory check. Both runs delivered 596 correct answers and the same 46 wrong ones. The prompt hashes and action token IDs matched on all 1,374 eligible attempts, yet the policy chose a different action on 15 of them.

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

I timed the seed 0 trainers directly. For seeds 1 and 2 I counted the full worker allocations. These measurements cover different stages, so I report them separately.

| Platform | What I used it for | Scope |
|---|---|---|
| Modal | Seed 0 training | Across SFT, R-m and R-z, the trainers ran for 84.87 minutes on eight B200s (678.93 GPU-minutes). This includes the R-m recovery. |
| Modal | Seed 0 scoring | Scoring the base and six checkpoints on both development splits and the 64 ordinary requests took 11.10 minutes on one B200. |
| Modal | Training seeds 1 and 2 | The training workers used 107 min 54 s on eight B200s (863.2 GPU-minutes). Scoring used 19 min 1 s on one B200 (19.02 GPU-minutes). Both times include earlier attempts. |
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
