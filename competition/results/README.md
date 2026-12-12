# Live evaluation

Across three generation seeds, R-m delivered 567 more correct answers and 145 fewer wrong ones than the prompted base. The 4,500 decisions per policy come from 1,500 questions. All 4,134 eligible prompts had identical token hashes within their seed pairs. Both policies had to abstain on the same 366 remaining slots.

![Utility gain and deliveries per 100 decisions](live-comparison.png)

| Seed | Policy | Utility | Correct | Wrong | Coverage | Error among releases | CHECK | SEARCH | Lookups | Extra tokens | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261210 | Base | 0.097556 | 403 | 84 | 32.47% | 17.25% | 462 | 0 | 0 | 93,317 | 1447.1 |
| 20261210 | R-m | 0.302447 | 596 | 46 | 42.80% | 7.17% | 4 | 79 | 72 | 14,594 | 1284.3 |
| 20261211 | Base | 0.058790 | 399 | 102 | 33.40% | 20.36% | 468 | 0 | 0 | 96,286 | 1422.8 |
| 20261211 | R-m | 0.281180 | 591 | 55 | 43.07% | 8.51% | 5 | 76 | 71 | 13,596 | 1258.8 |
| 20261212 | Base | 0.045414 | 400 | 109 | 33.93% | 21.41% | 494 | 0 | 0 | 97,594 | 1451.3 |
| 20261212 | R-m | 0.287462 | 582 | 49 | 42.07% | 7.77% | 8 | 75 | 63 | 13,133 | 1380.4 |

The base averaged 0.067253 and R-m averaged 0.290363. The paired difference was +0.223110 [95% interval +0.188934 to +0.257363]. We drew 10,000 samples of whole questions within family, retaining every generation seed and both policies. This interval conditions on the three seeds run. Each invocation used one B200. The slowest live evaluation took 1,451.28 seconds with staged inputs, including model startup and grading.

R-m chose CHECK only 17 times, versus 1,424 for the prompted base. It chose SEARCH 230 times and executed 206 lookups. The base never searched. Net verification cost fell despite the additional lookups. Action frequencies alone cannot show whether a policy chose good occasions to intervene.

## Independent generated maths diagnostic

A single generation seed on 100 generated items gave the base 47 correct deliveries and eight errors, and R-m 73 correct and seven errors. Utility rose from 0.226759 to 0.519302. Only 74 policy inputs had identical nonempty prompt hashes and four more cases forced both systems to abstain. The other 22 differed in input or eligibility. Treat this as an end-to-end diagnostic. It does not establish transfer on fresh factual or multi-hop questions.

The [primary run log](live-test.json) and [generated maths log](live-fresh.json) include per-run timings, input and output digests, physical usage and paired intervals. [Reproduction instructions](../release/REPRODUCE.md) explain the live command and independent verification.

## Further checks

* [Paired study](research.md) compares policies on identical saved outcomes. It covers three training seeds, supervision, calibration and the SimpleQA diagnostic.
* [Evidence study](evidence.md) measures what happened when retrieval changed on 300 questions.
* Download [the interactive application trial](applications.html) and open it in a browser. It compares saved responses on 24 original scenarios. The prompted base got 11 of 16 answerable requests right and R-m got 13. Both withheld all eight requests with insufficient information. Four cases improved and two worsened. The first answer differed in six cases. In five more, only the stated confidence changed. This is a curated illustration, with no live inference or claims about actual user traffic.

## Explore the decisions

[Try the decision explorer](explorer.html) by downloading the HTML and opening it locally. Choose an action on 24 illustrative cases, compare both recorded policies, then change the cost of a wrong answer on the separate paired study. No inference runs in the browser.

The base generated 943,509 first-answer tokens and 287,197 additional tokens, or 1,230,706 total. The selected system generated 943,509 and 41,323 respectively, or 984,832 total. That is 85.6% fewer extra tokens and 20.0% fewer generated tokens overall. Input and action-scoring tokens are outside this measure. Summed evaluator time across the three seeds fell from 4,321.17 to 3,923.60 seconds. These staged timings include startup, generation, action scoring and grading. They exclude artifact downloads and placement.

See the [fixed-decision analysis](fixed-decisions.json) for the cost and intervention estimates and the [four figures](figures/) for the measured comparisons.

See the [packaged command rehearsal and fresh question examples](rehearsal.md) for the repeated seed, changed decisions and grader limitations.
