# What changed on identical first answers?

I wanted to compare two ways of teaching the policy when to verify. Supervised fine-tuning (SFT) gives it a single action to imitate. Mean-centered offline GRPO (R-m) gives it the measured utility of all four actions.

I used the same 1,500 questions as the [live evaluation](README.md) and saved two first attempts per question. At decision time each policy saw the question, candidate, stated confidence, action menu and costs. I used the saved outcomes to score its choice afterwards.

The 3,000 decisions include 226 unusable first answers that forced abstention. Both attempts on each question shared a SEARCH outcome. Of 1,500 queries, 1,248 reached the index. I charged each decision for the work its chosen action would require.

## How did the training recipes compare?

| Training seed | SFT utility | R-m utility | R-m minus SFT [95% interval] | Correct, SFT to R-m | Wrong, SFT to R-m |
|---|---:|---:|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [+0.00951, +0.06095] | 1223 to 1172 | 151 to 97 |
| 1 | 0.25657 | 0.28261 | +0.02603 [+0.00036, +0.05242] | 1210 to 1045 | 146 to 65 |
| 2 | 0.26595 | 0.31054 | +0.04459 [+0.01729, +0.07230] | 1225 to 1208 | 141 to 87 |
| Mean | 0.25964 | 0.29479 | +0.03515 [+0.01459, +0.05629] | 1219.3 to 1141.7 | 146.0 to 83.0 |

At every training seed R-m delivered fewer correct answers and fewer wrong ones than SFT. On average it gave up 2.59 correct answers per 100 decisions to avoid 2.10 errors. With a mistake costing three correct answers, the lower bound of the paired interval exceeded the +0.005 margin I set in advance. The gain was smaller than the +0.08928 measured on development.

### Checking rejected answers

I repeated the blind alias review on the six paired checkpoints after seeing the original results. I counted each distinct question and delivered string once for review, then restored its frequency by policy and seed. The reviewer saw the question, candidate, key and any factual aliases. It saw no policy names, seed IDs or original grades. Each policy contributed 3,000 decisions per seed. The [audit record](grading-sensitivity.json) gives the extra credits per seed and all four sets of intervals.

| R-m minus SFT | Seed 0 | Seed 1 | Seed 2 | Mean and 95% interval |
|---|---:|---:|---:|---:|
| Original grader | +0.03484 | +0.02603 | +0.04459 | +0.03515 [+0.01459, +0.05629] |
| Credit 63 non-maths matches | +0.02417 | −0.00463 | +0.02592 | +0.01515 [−0.00313, +0.03385] |
| Include 20 maths equivalents | +0.00017 | −0.02730 | +0.00325 | −0.00796 [−0.02379, +0.00813] |
| Omit six doubtful non-maths matches | +0.00017 | −0.02330 | +0.00592 | −0.00574 [−0.02216, +0.01049] |

The second and third rows give SFT 117 and 176 extra credits respectively, compared with 72 and 79 for R-m. The mean in the third row changes by 4 × (79 − 176) / 9,000. Six acceptances raised concerns about unsupported details or precision. The last row withholds credit for those six while retaining the maths equivalents. The intervals use the same question draws as the original study. They condition on the alternative judgments and exclude uncertainty about the grader. No human independently validated those judgments. The analysis covers false negatives only. I didn't retrain the models or change the original grades.

### Penalty and uncertainty

In an exploratory calculation I kept the decisions fixed and changed the penalty for an error. Halving it reduced the mean advantage to +0.00365 and doubling it increased the gain to +0.09815.

I drew 10,000 bootstrap samples at seed 20261210. Each draw resampled whole questions within each family, keeping both first attempts, all policies and the three paired training seeds together. The intervals describe uncertainty over questions for those seeds. For HotpotQA I also resampled groups of questions connected by supporting titles. That gave +0.02444 [−0.00378, +0.05259], leaving the multi-hop result uncertain.

I chose checkpoints on development data before opening the test set. For R-m seed 1 I used the first epoch. The other five runs in the primary comparison used their final checkpoints.

![Paired seed contrasts](paired.png)

## Where the selected policy helped

| Comparator | Utility | Selected R-m minus comparator [95% interval] |
|---|---:|---:|
| Prompted base | 0.06333 | +0.22790 [+0.18983, +0.26645] |
| Always ANSWER | 0.11433 | +0.17690 [+0.14004, +0.21476] |
| Always CHECK | 0.13141 | +0.15983 [+0.12017, +0.20077] |
| Always SEARCH | -0.08328 | +0.37451 [+0.31404, +0.43657] |
| Always ABSTAIN | 0.00000 | +0.29123 [+0.25918, +0.32264] |
| Confidence | -0.05780 | +0.34903 [+0.28977, +0.40962] |
| Confidence plus family | 0.11266 | +0.17857 [+0.12988, +0.22904] |
| Supervised value | 0.27112 | +0.02011 [-0.00596, +0.04600] |
| Supervised value plus family | 0.27929 | +0.01194 [-0.01489, +0.03860] |
| Within-family frequency match | 0.15565 | +0.13558 [+0.10456, +0.16671] |
| Replace CHECK and SEARCH with ANSWER | 0.28533 | +0.00590 [-0.01027, +0.02194] |
| Z-normalized GRPO at seed zero | 0.27684 | +0.01439 [-0.00759, +0.03737] |

The final R-m adapter from seed 0 scored 0.29123. The strongest control I found on the development set was a supervised router that also knew the task family. Its overall difference from R-m was too small to resolve on test. On multi-hop questions the router led by 0.02098.

The adapter outperformed a random allocation with the same action frequencies. When I kept its abstentions and replaced only CHECK and SEARCH with ANSWER, the difference was small and uncertain. Those comparisons answer different questions. A policy can choose well when to abstain even if its checks and searches add little.

## Risk and coverage

| R-m seed 0 release rule | Threshold | Test coverage | Error among releases | Correct per decision |
|---|---:|---:|---:|---:|
| primary | 0.750000 | 42.30% | 7.64% | 39.07% |
| risk_05 | 0.615385 | 42.47% | 7.77% | 39.17% |
| risk_10 | 0.145455 | 46.93% | 11.08% | 41.73% |
| risk_20 | 0.000000 | 47.80% | 12.27% | 41.93% |

The cutoffs chosen for 5% and 10% error both missed their targets on test. At the 10% target, the strongest fitted router had 7.36% error at 41.23% coverage. I kept the original cutoffs throughout. If a policy releases nothing, coverage is zero and error among releases is undefined.

![Operating points](delivery.png)

## Mechanism and limits

* The selected policy chose CHECK on 12 of 3,000 decisions, too few to judge when checking helps. In each of five prespecified confidence bins, R-m searched more frequently on mistakes a search could fix. Only the highest bin's interval excluded zero. I treat the pattern as suggestive given the number of bins and family comparisons.
* Among wrong first answers where the policy intervened, R-m corrected 39.64% and SFT corrected 36.21%. Among initially correct answers where they intervened, the two policies spoiled 9.07% and 13.11% respectively. The policies chose different questions for verification. The data list failed interventions separately.
* When the predicted gap between actions was at least 0.02, R-m led SFT by +0.05167 [+0.02194, +0.08222]. Below the threshold it led by +0.00825 [−0.01744, +0.03281]. The second interval is too wide to establish practical parity. Splitting on observed outcomes instead gives +0.20799 and −0.02078, but that split requires hindsight. An oracle with access to the feasible outcomes led SFT by +0.29689 [+0.26635, +0.32884].
* In 625 of the 11,111 training groups, the best and worst rewards differed by less than 0.05. Those groups accounted for 0.000673% of total squared advantage under mean centering and 5.466% under z-normalization. The remaining groups accounted for 99.999327% and 94.534%. Mean absolute advantages were 0.544 and 0.770, and the median gap between the two best actions was 0.0046. These calculations use the training rewards. They measure no gradients. At seed 0 the policies chose different actions 387 times and R-m made 31 fewer errors. The utility interval includes zero, and R-z ran at only one seed.
* Seed-zero SFT, R-m and R-z took 348, 1,390 and 1,390 distinct updates. Maximum logged gradient norms were 9.833, 0.684 and 1.182. Counts above the 1.0 clipping threshold were 19, 0 and 2. R-m resumed from step 1,325 after reaching 1,335, so the repeated updates count once. These comparisons concern fixed recipes. The SFT arm learns a hard action label while the GRPO arms see four utilities. The experiment does not isolate an optimizer effect.
* Trainer and serving scores differed in smoke testing. All reported inference used the pinned serving implementation. Held-out evaluation makes no claim about another inference engine.

![Allocation by first-answer confidence](rescue.png)

## Transfer to SimpleQA

On SimpleQA I kept the same local index and used two first attempts per question. The base released 35 of 1,000 answers, all wrong. R-m released 65, of which 54 were correct and 11 wrong. SEARCH supplied 52 of those 54 correct answers.

Mean utility rose from -0.10902 to +0.01509, a difference of +0.12411 [+0.07506, +0.17524]. R-m still answered only 6.5% of the time and made errors on 16.92% of its releases. I used normalized string matching without a separate model grader, so valid alternative answers can be missed.

The [paired tables](paired.json) include all controls, family breakdowns, the component analysis, counts, tokens, timing estimates, confidence bins and thresholds. I reconstructed the branch timings from saved calls. Use the [live log](live-test.json) for end-to-end timings. The [transfer tables](transfer.json) cover SimpleQA separately.

## Failures and ordinary behavior

Of the 3,000 first attempts, 151 failed parsing and 75 were truncated. Of 2,774 CHECK attempts, three failed parsing and three were truncated. Another 252 queries failed before lookup, leaving 1,248 executed lookups. I charged for each lookup even when the reader failed. Neither a missing candidate nor a failed intervention earned a delivery.

I also left the adapter active throughout 64 ordinary requests. The selected checkpoint scored 62 and its paired base scored 61. This sample is too small to rule out regressions. The instruction-following check flagged SFT at epoch one for seeds 1 and 2 and at the final checkpoint for seed 2.

I compared the two scoring engines on 57 eligible development decisions per policy. They disagreed on 12 of 399 choices across the seven policies. For the selected adapter, the numerical scores differed but all 57 actions agreed.

## Revaluing the recorded choices

Across 9,000 paired decisions R-m gave up 233 correct answers to avoid 189 mistakes. What price would make that exchange worthwhile? I kept the recorded decisions, release threshold and verification costs fixed. The estimated break-even penalty was 1.326 correct answers per mistake [95% interval 0.848, 2.072]. The estimated gain clears the +0.005 practical margin when the penalty exceeds 1.564. This calculation is exploratory. Both policies trained with a penalty of three, and a different penalty during training could change their decisions.

The selected checkpoint intervened on 151 of 3,000 paired decisions, choosing SEARCH 139 times and CHECK 12 times. Keeping the first answer on those decisions would have cost 34 correct releases and avoided three errors. After accounting for verification costs, the estimated gain was +0.117 per intervention [−0.205, +0.436], or +0.00590 per decision overall. There were too few checks to conclude that checking is harmful. The [calculation](fixed-decisions.json) uses saved outcomes. The live runs recorded 247 interventions in 4,500 decisions on a different set of first attempts.
