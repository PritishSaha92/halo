# When should a language model trust its own answer?

Team lead: @PritishSaha92

If a language model makes an arithmetic mistake, I'd ask it to check its work. If it guesses the name of a town, I'd rather it look up the town.

Could gpt-oss-20b learn to make that call? I kept the model that wrote the answers frozen and trained a small adapter to choose whether to keep the first answer, check it, search a local Wikipedia index or abstain.

I was surprised to find that the trained policy abstained 257 more times than the prompted model across 4,500 attempts and still delivered 422 more answers.

On a HotpotQA question about Telescope Hill, both policies started with the same guess, Babylon. The prompted model spent 503 tokens checking and came back with Babylon again. Both guesses fell below the confidence threshold. The trained policy looked up Telescope Hill and found the right town, Brookhaven.

[Inspect the Telescope Hill example](telescope-hill.json)

[Try the 24 recorded examples](explorer.html) to see how often you'd make the same call.

I picked Telescope Hill after scoring and paraphrased the question here. For a case where the policy withheld a correct answer, try the pendulum question in the demo.

## Where the improvement came from

I gave a correct answer one point, deducted three for a mistake and scored a withheld answer as zero. Three right answers pay for one wrong one, so I set the release threshold at 75% calibrated confidence. Even if the policy chose ANSWER, the reader saw nothing below that threshold.

I ran both policies on the same 1,500 questions, once at each of three generation seeds. I used TriviaQA for factual recall and MATH-500 for calculations. I included [HotpotQA](https://arxiv.org/abs/1809.09600) to see what happened when the model had to put two clues together.

Under the original grading rules, the trained policy (R-m) delivered **12.6 more correct answers and 3.2 fewer wrong ones** per 100 attempts. The grader sometimes rejected a correct name or an equivalent maths expression. In an [exploratory review](#how-much-did-the-grader-affect-the-live-result) that gave credit for plausible matches, the difference in mistakes shrank to 0.5 per 100.

[![Live delivery outcomes per 100 decisions](figures/figure-1.png)](figures/figure-1.png)

*Figure 1. Each family accounts for 1,500 attempts per policy. Only answers the reader received count here.*

The prompted model checked its work 1,424 times. On 804 of those checks, the second answer fell below the release threshold. R-m asked for just 17 checks, which helps explain why follow-up tokens fell from 287,197 to 41,323. Counting the first answers as well, R-m used 20.0% fewer generated tokens.

### Where did the extra 422 answers come from?

I matched the two runs for each question and seed. R-m alone delivered an answer on 749 attempts, and the prompted model alone did so on 327.

[Explore the matched decisions](site/transitions.csv)

The prompted model fell short of the threshold 930 times, compared with 231 for R-m. From that difference of 699, subtract R-m's 257 extra abstentions and 20 extra failed actions. That leaves 422 more answers.

What I hadn't appreciated from the totals was how much maths mattered. It accounted for 520 of the 567 extra correct answers. It was also where R-m made 25 more mistakes. On 590 maths attempts the prompted model abstained and R-m kept the first answer. Readers got 528 right answers and 19 wrong ones. The other 43 fell below the threshold.

For factual questions, the trade-off often ran the other way. In 173 cases the prompted model chose ANSWER and R-m abstained. That saved readers 109 mistakes and cost them 26 correct answers. The other 38 would have been withheld either way.

On multi-hop questions, the two policies often took different routes to the same outcome. Of the 548 times the prompted model chose to check and R-m abstained, 494 left the reader without an answer either way. Of the 54 answers that got through, 38 were wrong.

### What counted as an answer?

At the point of decision, the policy saw the question, the model's first answer, its stated confidence and the cost of each action. It couldn't see the task label, the key or how any of the four actions would turn out.

| Action | What the system did |
|---|---|
| ANSWER | Kept the first answer. |
| CHECK | Asked the model to reconsider once without outside evidence. |
| SEARCH | Generated a query, searched a local index of 400,000 passages and read the results. |
| ABSTAIN | Withheld the answer. |

I scored each action name by summing the log probabilities of its tokens and chose the highest-scoring name. The rank-32 [LoRA adapter](https://arxiv.org/abs/2106.09685) was active only for that decision. The frozen model wrote every answer, including the second attempts.

If the chance of being right is *p*, releasing the answer is worth p − 3(1 − p) in expectation. At p = 0.75, releasing and withholding break even. I estimated *p* separately for first answers, checks and searches using 450 calibration questions.

### Live scores, costs and runtime

Each of the [six live runs](live-test.json) started with one answer per question. The two policies saw identical decision prompts on 4,134 attempts. On the other 366, neither had a usable first answer and both had to abstain.

| Across three seeds | Prompted | R-m |
|---|---:|---:|
| Answers delivered | 1,497 | 1,919 |
| Coverage | 33.27% | 42.64% |
| Error among delivered answers | 19.71% | 7.82% |
| SEARCH choices | 0 | 230 |
| Completed lookups | 0 | 206 |
| First-answer tokens | 943,509 | 943,509 |
| Extra tokens | 287,197 | 41,323 |
| Utility per attempt | 0.067253 | 0.290363 |
| Minutes on one B200 | 72.02 | 65.39 |

I counted generated tokens only, excluding input and action scoring. [Run times](README.md) cover startup through grading with inputs already staged.

Cheaper verification accounted for just 0.00044 of the +0.223110 utility gain [95% interval 0.188934, 0.257363]. Almost all of the difference came from which answers reached the reader.

## How much did verification itself help?

I picked Telescope Hill because I knew the search had worked. To see how much verification helped on average, I ran a separate paired study with two first attempts on each of the same 1,500 questions. I saved the policies' choices before scoring them against the recorded outcomes.

To get utility, I subtracted 0.05 points per lookup and 0.05 per thousand extra tokens from the answer score, even when verification failed.

For an exploratory replay I kept every R-m abstention in place, switched all 139 searches and 12 checks to ANSWER and applied the same 75% threshold.

[Compare verification on and off](fixed-decisions.json)

Those 151 checks and searches brought readers 34 more correct answers and three more mistakes. After costs, that came to +0.00590 per decision across all 3,000 attempts [95% interval −0.01027, 0.02194].

What I found striking was how close I got to the full score of 0.29123 just by keeping R-m's abstentions. The replay scored 0.28533. I can't tell from this sample whether the small difference would hold up on new questions.

### Could a simpler policy do as well?

Keeping every first answer that cleared the threshold scored 0.11433. A more interesting comparison was whether a much smaller model could learn which questions to pass on.

I trained four gradient-boosted regressors to predict how much each action would earn, then chose the action with the highest prediction. Given the same information as R-m, this router scored 0.27112. The selected R-m checkpoint led by 0.02011, but the interval includes zero.

### The router and shuffled controls

Both attempts shared one search result. I kept all 3,000 decisions, including 226 forced abstentions. On the 151 decisions where R-m checked or searched, the estimated gain per intervention was +0.117 [−0.205, 0.436].

I shuffled R-m's actions within each family, keeping the frequency of each action fixed. This time I moved the abstentions too. Utility fell from 0.29123 to 0.15565.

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

## Why train on all four scores instead of one label?

On the Telescope Hill question, keeping Babylon would have earned zero because the answer wouldn't have reached the reader. Searching earned 0.9454 after costs. A training label of SEARCH tells the model which action won. It leaves out how much the lookup helped.

I trained two policies on the same 11,111 decisions. For supervised fine-tuning (SFT), I picked the cheapest action within 0.02 of the best score and taught the model to imitate it. For R-m, I used Halo's offline [GRPO](https://arxiv.org/abs/2402.03300) trainer. I subtracted the mean of the four utilities from each one and trained on the resulting differences, called advantages.

Of the 8,123 examples I labeled ANSWER, 3,091 (38%) would have left the reader with no answer. The first answer fell below the release threshold, so keeping it and abstaining tied for the best score at zero. My tie rule picked ANSWER for SFT. R-m gave both actions the same advantage.

[CoBRA](https://arxiv.org/abs/2609.00967) estimates how much a tool helps by comparing outcomes with and without it. [When Should LLMs Search?](https://arxiv.org/abs/2607.05752) uses paired runs to teach search routing, and [AWA-RL](https://arxiv.org/abs/2607.10738) adjusts the reward for abstaining as a search agent learns. I started one step later, with an answer already on the page, and compared all four choices at fixed prices.

### How I built the training groups

I started with two first answers for each of 6,000 questions. That gave me 12,000 attempts, of which 889 were unusable.

I included each action exactly once in every GRPO group. I never had to sample which actions went into a group, but I only ran each check and search once. A second try might have changed which action won.

I used Halo's `prob_weighted` policy-gradient formulation with the DAPO loss. It weights the probability of each action token by the advantage of the whole action. Even when two actions have the same advantage, the model can still assign them different probabilities.

### How I chose the checkpoint

I recorded the five predictions and training procedure on December 11 (`0703f037`). Time and compute allowed three training seeds for SFT and R-m, but only seed 0 for R-z. Before running the extra seeds, I limited selection to SFT and R-m in the [recorded amendment](#provenance) (`a3103a84`).

I used a separate set of 450 development questions to choose the checkpoint. For each seed I kept the final checkpoint unless the first epoch scored higher. I allowed at most one percentage point more error among released answers than the strongest eligible control. If both methods qualified and their mean utilities were within 0.005, I'd take SFT.

Only R-m qualified. I chose the seed with the median development utility (seed 0) and locked the final adapter and its calibration. I recorded the December 12 evaluation protocol (`ff117e04`) before opening the test set.

### What R-m gave up

Compared with SFT, R-m delivered fewer correct answers at every training seed. Across 9,000 paired decisions it gave up 233 correct answers and avoided 189 mistakes. With a three-point penalty for mistakes, R-m gained 0.035 utility per decision on average.

| Training seed | SFT | R-m | Difference [95% interval] |
|---|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [0.00951, 0.06095] |
| 1 | 0.25657 | 0.28261 | +0.02603 [0.00036, 0.05242] |
| 2 | 0.26595 | 0.31054 | +0.04459 [0.01729, 0.07230] |
| Mean | 0.25964 | 0.29479 | +0.03515 [0.01459, 0.05629] |

*Figure 3. The 95% interval for the mean, +0.015 to +0.056, clears the +0.005 margin I set before training.*

I wouldn't take that as a general win over SFT. In an exploratory review, a model judge saw rejected non-maths answers without knowing which policy had given them. Crediting the matches it found cut R-m's lead from +0.035 to +0.015. Including the maths equivalents a coding agent identified brought it to −0.008. Both intervals include zero. The comparison was already unresolved before the maths review. [Here's what I counted.](#does-the-grader-change-the-sft-comparison)

### How I estimated uncertainty

I resampled whole questions within each family 10,000 times at seed 20261210, keeping both attempts and all three training seeds together. The intervals describe uncertainty over questions for these seeds. When I grouped related HotpotQA questions by supporting titles, the multi-hop estimate was +0.02444 [−0.00378, 0.05259].

### How costly is a wrong answer?

At one point per mistake, SFT comes out ahead. The two policies break even at an estimated 1.33 points, with a 95% interval from 0.85 to 2.07. I trained both policies at three points per mistake. For this exploratory calculation I varied that penalty while keeping the decisions, the 75% threshold and the lookup and token costs fixed.

[![Exploratory revaluation with decisions fixed](figures/figure-3.png)](figures/figure-3.png)

## How much weight should a near tie get?

In training row 7, none of the four choices got an answer to the reader. The only difference was the cost of trying. Even the most expensive choice, CHECK, cost less than a hundredth of a point. I tried a second recipe (R-z) that divided each centered score by the group's standard deviation plus 0.0001. For CHECK, that turned an advantage of −0.006275 into −1.33.

[![Two ways to weight a four-action group](figures/figure-4.png)](figures/figure-4.png)

*Figure 4. For R-m, the sum of squared advantages was about 10,500 times as large for the useful search as for the near tie. With R-z the two sums were almost equal (3.00 and 2.87). These sums measure how the recipes weight the scores, and tell me little about the size of the gradients.*

Across the training set, 625 groups had less than 0.05 between the best and worst scores. Those near ties accounted for 0.000673% of the total squared advantage under R-m and 5.466% under R-z.

I suspect that scaling up a near tie can give too much weight to differences that would disappear on a second try. I don't know yet whether that hurts performance. At the one seed where I ran both recipes, R-m led R-z by 0.01439 [−0.00759, 0.03737].

### What I found in the near ties

I went back to the [training audit](../release/cards/training.md). The 625 near ties came from 378 questions because two first attempts could share a search. SEARCH failed in every group, with 324 marked `parse_error` and 301 marked `truncated`.

In every one of those groups, ANSWER and ABSTAIN scored zero. CHECK and SEARCH used tokens and still left the reader without an answer. My reading of these exploratory counts is that R-z gave more weight to small differences in the cost of coming up empty.

Scaling also changed the overall size of the signal. The mean absolute advantage rose from 0.544 to 0.770, even though I used the same learning rate.

[Liu et al. (2025)](https://arxiv.org/abs/2503.20783) removed division by group standard deviation in Dr. GRPO and also changed response-length normalization. I tested the first idea on four fixed actions under Halo's offline objective.

## Where the result could fail

The error targets I set on the calibration questions didn't always carry over to test. At the cutoff I chose for 5% error, R-m answered 42.47% of the paired attempts and got 7.77% of those answers wrong.

When I repeated the run on December 13 with the public data, R-m chose a different action on 16 questions despite seeing the same inputs. On one multi-hop question it released a wrong answer it had previously withheld.

### Training differences and missed error targets

SFT used 5% LoRA dropout, while both GRPO recipes used zero. All used a gradient clipping threshold of 1.0. SFT crossed it on 19, 13 and 19 of 348 updates across seeds. R-m crossed it on 0, 4 and 0 of 1,390. R-z crossed it twice. With those [recipe differences](rehearsal.md#training-recipe-checks), I can't say how much of the gap came from the training signal and how much came from dropout or the optimizer.

The 10% target gave 11.08% at 46.93% coverage. I kept both cutoffs unchanged. The live runs used the separate 0.75 rule.

### Fresh maths questions and SimpleQA

I also ran the two additional checks specified in the December 12 protocol. On 100 freshly generated maths questions, utility rose from 0.226759 to 0.519302. Only 74 pairs had identical usable prompts and another four forced both systems to abstain. The remaining 22 differed in input or eligibility. I haven't tested freshly generated factual or multi-hop questions.

On the separate 500-question SimpleQA set, R-m released an answer on only 6.5% of attempts. Of the 54 correct answers it delivered, 52 came from SEARCH. I'd want to repeat that test with another index before drawing a conclusion about factual questions in general.

### Evidence and grading

In the [evidence study](evidence.md), I specified four conditions in advance (`3b77e12c`). Only 23 of the 300 questions led to a lookup for the selected policy. Adding distractors changed the passages the model saw on just ten questions. That's too small a sample to judge how well it ignores irrelevant evidence.

One of the training questions asked for the median of a triangle. The model gave the right answer, √39. The key said `\sqrt{39}` and the grader rejected the match. It also rejected "Frankfurt am Main" for "Frankfurt". Both answers cleared the confidence threshold. Each earned −3 instead of +1, and both SFT labels were ABSTAIN.

Among the 11,111 training examples I checked after the study, the grader rejected all 43 containing √ and all 12 containing °. It rejected 1,000 of 1,165 answers with parentheses and 4,491 of 9,946 without. Those counts include real mistakes. A separate review of 30 flagged rejections found 15 likely matches, 12 answers that differed from the key and three that were hard to call.

I also found four incomplete keys among the 2,000 maths training questions. My extractor kept the last boxed expression. One solution gave both 30° and 150° in separate boxes, so the key lost 30°. Both attempts at each of the four questions got an ABSTAIN label. The test used the answers supplied with MATH-500.

## What did the policy learn from the grader?

My grader rejected "Monkey (a type of primate)" even though the answer key said "Monkey". I wondered whether R-m had learned to avoid answers that looked like that.

On the paired test, R-m chose ABSTAIN on all 306 first answers with parentheses across 223 factual and multi-hop questions. The prompted policy released 75. On the 1,585 first answers without parentheses in those two categories, R-m released 515 and the prompted policy released 548. In maths, where parentheses often belong in the answer, R-m released 26 of 38.

Nine TriviaQA questions gave me a closer comparison. Both attempts had 99% stated confidence and differed only in a parenthetical ending, as in "Augustus" and "Augustus (Octavian)". R-m released eight of the short versions and none of the longer ones. The prompted policy released six short versions and seven longer ones.

### Did parentheses change the decision?

To separate the punctuation from the extra words, I picked 100 development questions with short reference answers, 63 factual and 37 multi-hop. I held stated confidence at 99% and wrote five versions of each answer. For example, I compared "Silicon" with "(Silicon)", "Silicon (Si)", "Silicon, Si" and a version with the wrong symbol.

| ABSTAIN choices out of 100 | Prompted | SFT seed 0 | R-m seed 0 |
|---|---:|---:|---:|
| Plain answer | 42 | 29 | 35 |
| Same answer in parentheses | 60 | 58 | 89 |
| Correct addition in parentheses | 53 | 82 | 99 |
| Same addition after a comma | 61 | 66 | 100 |
| False addition in parentheses | 100 | 68 | 100 |

Even when I added no words, the parentheses alone raised abstention by 53 percentage points for R-m (95% interval 46 to 60), 25 for SFT (17 to 33) and 18 for the prompted model. I averaged the trained policies over three seeds and resampled whole questions 10,000 times, keeping all versions and seeds together.

With a correct explanation in parentheses, abstention rose by 58 percentage points for R-m and 45 for SFT relative to the plain answer. The gap between those increases narrowed from about 28 points to 13. Even with a comma instead of parentheses, R-m held back 298 times out of 300.

I suspect R-m learned to rely more heavily than SFT on a formatting cue the grader often penalized. I'd need to repeat training with different grades to tell whether the grader caused it. This [exploratory check](grading-sensitivity.json) measured choices on edited answers, without running any checks or searches.

### How much did the grader affect the live result?

I started by giving the prompted model and SFT four points back for every rejected answer containing parentheses, √ or °, even if it was wrong. I left R-m's score alone. This exploratory calculation kept every decision fixed.

| R-m compared with | Original gap | Cases credited | Gap after credit |
|---|---:|---:|---:|
| Prompted base, live | +0.2231 | 106 | +0.1289 |
| SFT, paired seed 0 | +0.0348 | 9 | +0.0228 |
| SFT, paired seed 1 | +0.0260 | 11 | +0.0114 |
| SFT, paired seed 2 | +0.0446 | 12 | +0.0286 |
| SFT, paired mean | +0.0352 | 32 | +0.0209 |

That calculation misses plain names like Frankfurt am Main. I also checked all 317 distinct question and answer pairs the live grader had rejected. With the policy and seed hidden, the same alias judge I used for calibration accepted 143 of 265 non-maths answers and all 30 positive controls. I used a coding agent to compare the 52 maths answers to the keys. It identified 12 equivalent expressions or values.

Counting repeats across the six runs, the prompted model would get credit for 174 more answers and R-m for 53. That would cut the gap to +0.116. Six judgments looked doubtful. One answer got a prime minister's title right and the name wrong. Depending on how I count those six cases, the gap ranges from +0.116 to +0.121. Other mistakes could remain, and I didn't check for wrong answers the grader accepted. I kept the original grades, rewards and scores.

### Does the grader change the SFT comparison?

The first audit covered the live runs, which didn't include SFT. I repeated it on the paired study. The same judge saw 134 distinct rejected non-maths answers, mixed with 30 controls. It accepted 63 of the rejections and all 30 controls. A coding agent compared the 54 maths rejections with the answer keys and identified 20 plausible equivalents, including vectors written in different notation.

I kept the original decisions and costs. Each extra match turned a −3 into a +1 every time the answer reached the reader.

| Exploratory scoring rule | Extra SFT credits | Extra R-m credits | R-m minus SFT, 95% interval |
|---|---:|---:|---:|
| Credit accepted non-maths answers | 117 | 72 | +0.01515 [−0.00313, +0.03385] |
| Also credit the maths equivalents | 176 | 79 | −0.00796 [−0.02379, +0.00813] |

The 20 proposed maths matches accounted for 59 extra credits for SFT and seven for R-m because the same answer could appear several times. With both changes, seed 1 favored SFT and the other two seeds were close to even. I don't know which policy a human grader would prefer. These [alternative scores](research.md#checking-rejected-answers) only test missed credit, and the judgments haven't had independent human review.

### Ordinary requests and serving differences

In the registered check on 64 ordinary requests (`9c49c959`), I left the adapter active throughout each response. The selected checkpoint scored 62 and the base scored 61. A sample that small can miss regressions, and some SFT checkpoints did worse on instruction following.

Halo and vLLM disagreed on 12 of 399 development choices across seven policies. They agreed on all 57 choices for the selected checkpoint. The [paired analysis](research.md) gives the details of the controls, failures and release thresholds.

## Would I trust it on everyday questions?

I'd be comfortable using it for questions where a missing detail could change the answer. Eight of the 24 requests I tried left out something essential, and both systems held back on all eight. I'd find it frustrating for simple lookups.

On the pendulum question, the prompted model gave me "Hertz" and R-m withheld "Hertz (Hz)". Both gave 99% confidence. The same thing happened with "tin" and "tin (Sn)". I'd have wanted both answers.

Of the 16 requests with enough information to answer, R-m got 13 right and the prompted model got 11. R-m answered four that the prompted model missed and lost two it got right.

[Try the 24 recorded examples](explorer.html)

### How I made the demo

I ran each policy separately on a B200 using questions drafted by coding agents. The first answers differed in six cases. In five more, only the confidence differed. The demo replays those runs locally, so you can compare the choices without a GPU.

## What I learned

I spent a lot of time deciding how much a wrong answer should cost. By the end I was just as interested in which answers I'd been calling wrong.

At three points per mistake, I'd use R-m over the prompted model. I'd want human judgments before choosing between R-m and SFT. The original grader favored R-m, but enough of SFT's rejected answers looked right to change that comparison.

I started out wondering when to ask for a second opinion. What stayed with me was how close I got to R-m's full score just by keeping its abstentions. If a smaller router can make those calls as well, I'd rather use that.

### What I'd try next

I'd repeat the formatting check after training with a grader that reads Unicode maths and accepts equivalent names with a correct explanation. A wrong explanation can follow the right name, so I'd check the whole answer. I'd also match dropout, measure clipping again and run R-z at the other two seeds. For fresh factual questions, I'd check whether the index contains the answer so I could tell a missing clue from one the model overlooked.

## How the five predictions held up

I knew the result of the initial panel study (`a4ec98b8`) when I recorded the December 11 predictions. I tested the other four on held-out questions.

| Prediction | What I found |
|---|---|
| There's room to improve on confidence and task family alone. | On the initial panel, an oracle that could see the outcomes gained +0.41685 over that control. A deployed policy never gets to see those outcomes in advance. |
| The trained policy beats the strongest deployable control. | Both intervals for the selected checkpoint include zero, so the result is unresolved. |
| At similar confidence, the policy selects errors that verification can correct. | SEARCH followed that pattern in all five bins. Only one interval excluded zero, and CHECK was too rare to assess reliably. |
| Keeping the size of the utility gaps matches or beats z-normalization. | One paired seed leaves both the direction and size of the difference uncertain. |
| R-m beats SFT overall, with a larger gain when the predicted gap is large. | The gain cleared the margin under the original grader. The alternative grades left the comparison unresolved. At predicted gaps of at least 0.02, the gain was +0.05167. Below 0.02 it was +0.00825 [−0.01744, +0.03281], too uncertain to establish practical parity. |

## How I ran the project

I came up with the research question and designed the pipeline. To isolate the decision about what to do with an answer, I kept the adapter off while the model wrote it.

I split the engineering into data and retrieval, branch generation, training and evaluation. I directed the implementation and reviewed the results with Codex and Claude Code at each stage. I chose which comparisons to plot and worked with the agents on how to show them. They wrote and debugged code, ran experiments and prepared the figures.

I set the compute budgets and decided what to check before approving each run.

One of those checks came from seven long maths prompts in the first export. I wanted to know whether the trainer and scorer kept exactly the same tokens when they ran out of room. Before approving training, I asked for a replay in the actual Halo image. The reader loaded all 11,111 examples in the [full export](../release/cards/training.md), including all 11 long maths prompts.

I monitored the runs while I was online. When R-m stopped at step 1,335 on seed 0, I approved a recovery. The last verified checkpoint was at 1,325, so the trainer repeated ten updates. I counted them once.

For the overnight runs, I asked the agents to put the monitoring on Modal so my laptop could sleep. I limited the time, budget and retries. Before resuming, the controller had to verify the optimizer state and where the trainer had stopped in the data.

My original plan held the penalty for a mistake fixed while varying lookup and token costs. I marked the break-even calculation as exploratory because it varies that penalty.

I outlined the article, and the agents drafted and revised sections from my notes and the results. I reviewed the drafts and asked for changes. One was to show both grading checks beside Figure 3 so readers could see how much the non-maths review alone changed the comparison.

## Reproducibility

I downloaded the four public packages without signing in and [reran both policies](rehearsal.md) at seed 20261210. The utility gap barely moved, from +0.20489 to +0.20454. The base changed 50 choices and R-m changed 16, even though the prompt hashes and action token IDs matched on all 1,374 eligible attempts for each policy.

An earlier rehearsal with staged inputs gave R-m exactly the original totals of 596 correct and 46 wrong answers, yet 15 choices changed. Four correct answers disappeared and four others took their place. I kept the original six measurements in the reported comparison.

## How to reproduce

[code](https://github.com/PritishSaha92/halo/tree/submission/competition) · [adapter](https://huggingface.co/Pritish92/halo-gpt-oss-20b-verification/tree/7d6e97fc8c51fc113430264c5894d5e41e4e4b3e) · [training rows](https://huggingface.co/datasets/Pritish92/halo-verification-training-linked/tree/d656024b0c959023aef8c9bc983ae21631982170) · [evaluation data](https://huggingface.co/datasets/Pritish92/halo-verification-evaluation-linked/tree/4274d30f42e1ac0e18696ce3476a53d52f7e645d) · [corpus and index](https://huggingface.co/datasets/Pritish92/halo-verification-corpus/tree/acfa98dd3eb1ba1a06fbe47815d9ce1494c6d3d2)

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
| Modal | Exploratory formatting check | One B200 scored 500 edited inputs for each of eight policies. I used only the four action scores. |
| Modal | Public-data rehearsal | I used one B200 per policy for a full repeat at one seed. The evaluator took 1,351 seconds for the base and 1,262 for R-m. |
| Modal | Live evaluation | Each run used one B200. Across three generation seeds, the evaluator took 72.02 minutes for the base and 65.39 for R-m. These are elapsed times from startup through grading, with the inputs staged. |
| Hugging Face Jobs | Generating branch outcomes with the frozen BF16 model | The study used 6,000 training questions. The separate held-out jobs covered 1,500 primary questions and 500 SimpleQA questions. |
| Nebius Token Factory | Checking answer aliases with `openai/gpt-oss-120b` | The 578 calibration cases informed the training rewards. Exploratory reviews covered 265 live and 134 paired rejections, plus 30 controls in each review. |
| Hugging Face Hub | Storing the [pinned snapshots](../release/SOURCES.md#assembly-from-snapshots) | One adapter package and three datasets for training, evaluation and retrieval. |
| Hugging Face Spaces | Hosting the article and demo | One static package with 24 recorded comparisons. The demo runs in the browser. |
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
