# What changed on identical first answers?

The [live runs](README.md) compare a prompted base with the selected deployment. This separate study asks whether mean-centered offline GRPO (R-m) improved on supervised fine-tuning (SFT) under the registered recipes. The sampler generated both first answers and each available intervention in advance. The policies saw only the question, current candidate and permitted decision inputs. Each model faced exactly the same 3,000 decisions. The 226 unusable first answers stayed in the denominator as forced abstentions. The 1,500 shared SEARCH outcomes incurred 1,248 physical lookups. Each decision is charged for the work its chosen action would incur.

## A smaller gain than on development

| Training seed | SFT utility | R-m utility | R-m minus SFT [95% interval] | Correct, SFT to R-m | Wrong, SFT to R-m |
|---|---:|---:|---:|---:|---:|
| 0 | 0.25639 | 0.29123 | +0.03484 [+0.00951, +0.06095] | 1223 to 1172 | 151 to 97 |
| 1 | 0.25657 | 0.28261 | +0.02603 [+0.00036, +0.05242] | 1210 to 1045 | 146 to 65 |
| 2 | 0.26595 | 0.31054 | +0.04459 [+0.01729, +0.07230] | 1225 to 1208 | 141 to 87 |
| Mean | 0.25964 | 0.29479 | +0.03515 [+0.01459, +0.05629] | 1219.3 to 1141.7 | 146.0 to 83.0 |

The registered difference clears +0.005, the upper edge of the practical tie band. On development it was +0.08928. Here R-m reduced both wrong and correct deliveries at every seed. Per 100 decisions it avoided 2.10 errors at the cost of 2.59 correct deliveries. A wrong delivery costs three correct ones under the registered utility. Halving that penalty while retaining the same decisions reduces the mean advantage to +0.00365. Doubling it increases the gain to +0.09815. The choice of error cost matters.

All intervals use 10,000 draws at seed 20261210. Resampling whole questions within each family preserves both slots, all policies and all three paired training seeds. Intervals condition on those training seeds. A separate Hotpot-only analysis resampling connected title components gives +0.02444 [-0.00378, +0.05259]. It leaves the multi-hop result uncertain. Seed 1 used the first R-m epoch. All other primary comparisons used final checkpoints. Test outcomes never entered epoch or product selection.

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

The selected deployment is R-m seed 0 final. Its paired utility was 0.29123. The strongest deployable control on development used a family-aware supervised value router. The interval against it crosses zero. On multi-hop the router led by 0.02098. The selected policy beat the matched allocation, yet replacing just its CHECK and SEARCH choices with ANSWER left a small, uncertain difference. That ablation preserves abstention decisions. The evidence supports better allocation relative to random, with no clear incremental utility from the interventions over retaining the same abstentions.

## Risk and coverage

| R-m seed 0 release rule | Threshold | Test coverage | Error among releases | Correct per decision |
|---|---:|---:|---:|---:|
| primary | 0.750000 | 42.30% | 7.64% | 39.07% |
| risk_05 | 0.615385 | 42.47% | 7.77% | 39.17% |
| risk_10 | 0.145455 | 46.93% | 11.08% | 41.73% |
| risk_20 | 0.000000 | 47.80% | 12.27% | 41.93% |

The 5% and 10% calibration targets were missed on test. At the 10% target, the strongest fitted router achieved 7.36% error at 41.23% coverage. Targets are empirical operating points. Zero coverage has undefined error. No cutoffs were refitted on these questions.

![Operating points](delivery.png)

## Mechanism and limits

* The selected policy chose CHECK on just 12 of 3,000 slots. Few wrong candidates were checked. SEARCH was more frequent on rescuable errors than on other errors within each pooled first-confidence bin, but only the highest bin's interval excluded zero. The five bins and family breakdowns make this exploratory evidence. We cannot make a general claim about CHECK.
* Across paired seeds, the fraction of wrong first answers corrected among attempted interventions was 39.64% for R-m and 36.21% for SFT. The corresponding fractions of correct candidates spoiled were 9.07% and 13.11%. Failed interventions appear separately in the data. The policies intervened on different populations.
* On the prospective split at predicted gap 0.02, R-m minus SFT was +0.05167 [+0.02194, +0.08222] above or at the threshold and +0.00825 [-0.01744, +0.03281] below. This does not establish parity for small gaps. Stratifying by realized outcomes instead gives +0.20799 and -0.02078. That split uses hindsight. Feasible oracle minus SFT was +0.29689 [+0.26635, +0.32884], leaving substantial room.
* At seed zero, 625 of 11,111 groups had reward spread below 0.05. They contributed 0.000673% of squared advantage under mean centering and 5.466% under z-normalization. The complements were 99.999327% and 94.534%. Mean absolute advantages were 0.544 and 0.770. The median best-minus-second-best gap was 0.0046. These are export-based reward diagnostics. R-m and R-z changed 387 choices and R-m had 31 fewer errors. Their interval crosses zero. Only one R-z seed ran.
* Seed-zero SFT, R-m and R-z took 348, 1,390 and 1,390 distinct updates. Maximum logged gradient norms were 9.833, 0.684 and 1.182. Counts above the 1.0 clipping threshold were 19, 0 and 2. R-m resumed from step 1,325 after reaching 1,335, so the repeated updates count once. These comparisons concern fixed recipes. The SFT arm learns a hard action label while the GRPO arms see four utilities. The experiment does not isolate an optimizer effect.
* Trainer and serving scores differed in smoke testing. All reported inference used the pinned serving implementation. Held-out evaluation makes no claim about another inference engine.

![Allocation by first-answer confidence](rescue.png)

## Transfer to SimpleQA

This diagnostic uses normalized string match, two slots per question and the same local index. The base released 35 of 1,000 slots, all wrong. R-m released 65, with 54 correct and 11 wrong. That is 6.5% coverage and 16.92% error among releases. Of the 54 correct answers, 52 came through SEARCH. Mean utility increased from -0.10902 to +0.01509, a difference of +0.12411 [+0.07506, +0.17524]. Coverage remains low. No separate model adjudication was performed. String matching can miss valid alternative answers.

The [paired tables](paired.json) include all controls, per-family breakdowns, paired component sensitivity, counts, token and latency summaries, allocation bins and thresholds. Branch latency sums are reconstructed costs. Use the live log for end-to-end timing. [Transfer tables](transfer.json) use a separate population.

## Failures and ordinary behavior

Of the 3,000 first answers, 151 failed parsing and 75 were truncated. Of 2,774 actual CHECK attempts, three failed parsing and three were truncated. There were 252 query failures before lookup and 1,248 issued lookups. A failed reader after a successful lookup still incurs the lookup cost. Neither a missing candidate nor a failed intervention earns a delivery.

With the decision adapter active on 64 ordinary prompts, the selected checkpoint scored 62 versus 61 for its paired base. The study is too small to rule out general regressions. Instruction-following drops were flagged on SFT epoch one at seeds 1 and 2 and SFT final at seed 2. They were retained in the record. On 57 eligible development decisions across seven policies, the two engines disagreed on 12 of 399 choices. The selected adapter agreed on all 57 choices despite numerical differences. Restrict this comparison to the measured requests and engines.

## Revaluing the recorded choices

With the same policies, release rule and intervention prices, R-m gave up 233 correct deliveries and avoided 189 wrong ones across 9,000 paired decisions. Including the extra cost of verification, the two recipes break even at a wrong-answer penalty of 1.326 correct answers [95% interval 0.848, 2.072]. The point estimate clears the +0.005 practical margin above 1.564. This is a secondary calculation on policies trained for a penalty of three. It does not predict how a retrained policy would behave.

On the selected checkpoint's 151 interventions in 3,000 paired slots, keeping the original answer instead would have produced 34 fewer correct and three fewer wrong releases. The chosen interventions netted +0.117 utility each [−0.205, +0.436] after costs, or +0.00590 per decision overall. SEARCH accounted for 139 interventions and CHECK for 12. The estimate for CHECK is too imprecise to conclude that checking is generally harmful. These are within-context comparisons on saved branches, distinct from the 247 interventions in 4,500 live decisions. See [the calculation](fixed-decisions.json).
