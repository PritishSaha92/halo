# Live evaluation

I compared the prompted base with the trained decision policy (R-m) on 1,500 questions at three generation seeds. Over 4,500 decisions, R-m delivered 567 more correct answers and 145 fewer wrong ones. The two policies saw matching prompt token hashes on all 4,134 eligible attempts and had to abstain on the same 366 others.

![Utility gain and deliveries per 100 decisions](live-comparison.png)

| Seed | Policy | Utility | Correct | Wrong | Coverage | Error among releases | CHECK | SEARCH | Lookups | Extra tokens | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261210 | Base | 0.097556 | 403 | 84 | 32.47% | 17.25% | 462 | 0 | 0 | 93,317 | 1447.1 |
| 20261210 | R-m | 0.302447 | 596 | 46 | 42.80% | 7.17% | 4 | 79 | 72 | 14,594 | 1284.3 |
| 20261211 | Base | 0.058790 | 399 | 102 | 33.40% | 20.36% | 468 | 0 | 0 | 96,286 | 1422.8 |
| 20261211 | R-m | 0.281180 | 591 | 55 | 43.07% | 8.51% | 5 | 76 | 71 | 13,596 | 1258.8 |
| 20261212 | Base | 0.045414 | 400 | 109 | 33.93% | 21.41% | 494 | 0 | 0 | 97,594 | 1451.3 |
| 20261212 | R-m | 0.287462 | 582 | 49 | 42.07% | 7.77% | 8 | 75 | 63 | 13,133 | 1380.4 |

Mean utility rose from 0.067253 to 0.290363, a gain of +0.223110 [95% interval +0.188934 to +0.257363]. I estimated the interval with 10,000 bootstrap samples, drawing whole questions within each family and keeping all three generation seeds and both policies together. The interval applies to the seeds I ran.

The prompted base asked for 1,424 checks and never searched. R-m chose CHECK 17 times and SEARCH 230 times, with 206 queries reaching the index. The reduction in checks more than covered the cost of those lookups. The [paired study](research.md) examines which questions benefited from verification.

## Independent generated maths diagnostic

I also ran both systems at one generation seed on 100 freshly generated maths questions. The base delivered 47 correct answers and eight wrong ones. R-m delivered 73 correct answers and seven wrong ones, raising utility from 0.226759 to 0.519302.

The first attempts differed in this trial. Only 74 pairs had identical usable prompt hashes, and four more forced both systems to abstain. The other 22 differed in input or eligibility. This trial measures the two systems end to end and leaves fresh factual and multi-hop questions untested.

The [primary run log](live-test.json) and [generated maths log](live-fresh.json) include per-run timings, input and output digests, physical usage and paired intervals. [Reproduction instructions](../release/REPRODUCE.md) explain the live command and independent verification.

## Further checks

* [Paired study](research.md) compares policies on identical saved outcomes. It covers three training seeds, supervision, calibration and the SimpleQA diagnostic.
* [Evidence study](evidence.md) measures what happened when retrieval changed on 300 questions.
* The [application trial](applications.html) compares recorded answers to 24 example requests. Of the 16 answerable requests, the base got 11 right and R-m got 13 right. R-m gained four and lost two. Both withheld answers on the eight requests with missing information. The first answer differed in six cases. In five more, only the stated confidence changed.

## Explore the decisions

[Try the decision explorer](explorer.html) by downloading the HTML and opening it locally. Choose an action on 24 illustrative cases, compare both recorded policies, then change the cost of a wrong answer on the separate paired study. No inference runs in the browser.

## Tokens and elapsed time

Both systems generated 943,509 tokens for their first answers. The base used another 287,197 tokens for verification, compared with 41,323 for R-m. Counting first answers brings the totals to 1,230,706 and 984,832 respectively. That's a saving of 85.6% on verification and 20.0% overall. Neither figure includes input tokens or tokens used to score actions.

Each run used one B200. Across three seeds the evaluator took 4,321.17 seconds for the base and 3,923.60 seconds for R-m. The slowest run took 1,451.28 seconds. I included startup, generation, action scoring and grading, and excluded placement and downloads.

The [fixed-decision analysis](fixed-decisions.json) contains the cost and intervention estimates. The [article figures](figures/) show the measured comparisons.

The [rehearsal report](rehearsal.md) explains why a repeated run changed some decisions and how to supply fresh questions and grading keys.
