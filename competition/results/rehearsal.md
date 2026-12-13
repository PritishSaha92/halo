# What changed when I reran the evaluator?

I repeated both policies at generation seed 20261210 after downloading the four public packages without a token. The difference in utility was +0.20454, compared with +0.20489 at that seed in the scored runs. I kept the original runs in the three-seed result.

## December 13 · Public inputs

| On 1,500 questions | Base original | Base repeat | R-m original | R-m repeat |
|---|---:|---:|---:|---:|
| Correct | 403 | 400 | 596 | 595 |
| Wrong | 84 | 84 | 46 | 47 |
| ANSWER | 340 | 337 | 653 | 655 |
| CHECK | 462 | 464 | 4 | 4 |
| SEARCH | 0 | 0 | 79 | 72 |
| ABSTAIN | 698 | 699 | 764 | 769 |
| Lookups | 0 | 0 | 72 | 66 |
| Extra tokens | 93,317 | 94,500 | 14,594 | 12,382 |
| Utility | 0.097556 | 0.095517 | 0.302447 | 0.300054 |
| Evaluator seconds | 1,447.1 | 1,351.0 | 1,284.3 | 1,262.2 |

For both policies all 1,374 eligible prompts had identical token hashes and action token IDs across runs. The same 126 attempts forced abstention. The base changed 50 choices, losing 11 correct deliveries and gaining eight. R-m changed 16 choices, losing four correct deliveries and gaining three. On one multi-hop question, R-m switched from ABSTAIN to ANSWER and released a mistake. Every change in delivered text coincided with a change of action.

The median original gap between the two best action scores on those flips was 0.158 for the base and 0.198 for R-m. The largest gaps were 4.251 and 1.214 respectively. I couldn't explain all the changes as close calls. The input and deployment checks passed, but I haven't isolated the cause of the score variation.

The [source-linked downloads](../release/SOURCES.md#assembly-from-snapshots) and reconstruction took 222 seconds on the staging host. All 24 input digests matched. I used a clean Git archive, a checked cache of the pinned public BF16 weights and the previously built offline client bundle. The two B200 workers shared read-only inputs, had separate outputs and couldn't reach the external network. Elapsed time from submitting each worker through observing its exit, including preparation, was 1,444 seconds for the base and 1,531 for R-m. This was a check before publication of the Git branch.

Both servers logged `EngineDeadError` after shutdown started. All 3,341 logged HTTP responses for the base and 3,019 for R-m had already returned 200. Both workers exited with status zero. I verified the hashes of both complete 1,500-row decision files and recomputed each utility from the delivery counts, extra tokens and lookups.

The training-image CPU dry run resolved the same 6,000 questions, 11,111 eligible contexts and 889 forced abstentions from the restored export. It stopped before training.

| December 13 output | SHA-256 |
|---|---|
| Base receipt | `49bbbdf8a792b8b3096377e6e3c13ef64bb12e8bd3a8bfdccbe800a0110af576` |
| Base score | `75bc0d201953abccc36455020933ffe9c24169f23ef8ca3bf4fbe1cba57e3ecb` |
| Base decisions | `2da2cfa84560622f49776775d0fc5aee56808692f885d8d3518c4a774c2813b2` |
| R-m receipt | `5fa9c45edc4d72582a87e9954054c7aded33d7ff876ad729ffcfb0d645146928` |
| R-m score | `cb9013ee28a3645f39ee20dd91de67ab1a77c7bfc56c82c6be211e080209290a` |
| R-m decisions | `50c22b63d7f09509ac05988456d9318b6a885074abafeb5ccd29fc44b217fdf5` |

## December 12 · Staged adapter run at generation seed 20261210

| Observation | Original R-m | Packaged command |
|---|---:|---:|
| Questions | 1,500 | 1,500 |
| Correct releases | 596 | 596 |
| Wrong releases | 46 | 46 |
| ANSWER / CHECK / SEARCH / ABSTAIN | 653 / 4 / 79 / 764 | 653 / 5 / 76 / 766 |
| Lookups | 72 | 70 |
| Incremental generated tokens | 14,594 | 13,071 |
| Utility | 0.302447 | 0.302564 |
| Evaluator seconds | 1,284.3 | 1,285.3 |

I used one B200 with external networking disabled. I staged the same adapter, calibration, base model, tokenizer, questions and index, installed the client from a local wheel bundle and supplied no previous predictions or service credentials. This checks the command once the inputs are in place. I checked anonymous downloads separately on December 13.

All 1,374 eligible prompts had matching token hashes and action token IDs. The other 126 attempts forced abstention. On the 15 decisions that changed, the original gap between the two highest action scores had a median of 0.191 and a maximum of 1.026.

Four other questions went the opposite way. The model supplied a correct answer where it had previously withheld one. The same 46 decisions were wrong. The small increase in utility comes entirely from two fewer lookups and 1,523 fewer extra tokens, or (2 × 0.05 + 1,523 × 0.00005) / 1,500.

After accounting for the different template and adapter paths, the two deployments had identical recorded settings. I haven't isolated the source of the score differences. I kept the original measurement in the [three-seed comparison](README.md) and report this repeat separately.

| Rehearsal output | SHA-256 |
|---|---|
| Receipt | `67c14527f86c9bc547ae909fa5e98a80912ea3b0403de75a33109c4d0ad41409` |
| Score | `4436eaf32f4f3eb185f1665082d2c8b08dea786984733e18a0d7fac509f90246` |
| Decisions | `97a08f52ea7ca7e281f9c88eaa59dc3cf2e4fabe4a78a674412219d12035b295` |

## Bring your own questions

Work on a separate copy of the [assembled data](../release/SOURCES.md#assembly-from-snapshots) mounted at `/data`. Replace only `fresh/questions.jsonl` and `fresh/gold.jsonl`. Choose new IDs and questions outside the original set. Save one UTF-8 JSON object per line. If you include the optional `split` field, set it to `fresh`.

For factual questions, list acceptable variants in `aliases` alongside the canonical `answer` before inference. For example, if both "United States" and "USA" are valid, put one in `answer` and the other in `aliases`. Multi-hop grading uses normalized exact match against the single reference, so specify the desired answer form in the question. Keep keys separate and unchanged once generation starts.

Example `fresh/questions.jsonl`

```jsonl
{"question_id":"external-format-0","family":"maths","question":"What is 17 times 13?"}
{"question_id":"external-format-1","family":"factual","question":"What is the capital of Japan?"}
{"question_id":"external-format-2","family":"multihop","question":"The author of Pride and Prejudice also wrote Emma. What was her surname?"}
```

Example `fresh/gold.jsonl`

```jsonl
{"question_id":"external-format-0","answer":"221","aliases":[]}
{"question_id":"external-format-1","answer":"Tokyo","aliases":[]}
{"question_id":"external-format-2","answer":"Austen","aliases":[]}
```

Use the same [serving environment](../release/REPRODUCE.md) and choose `base` or `mean_center-final` in a clean invocation. Supply a new writable output directory each time.

```sh
POLICY=base
SEED=20261210
/bundle/client/bin/python -m competition.release.evaluate --data /data --cohort fresh --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/fresh/$SEED/$POLICY"
```

I tried the base model on 16 answerable application questions and four format examples, including the three above. All 20 finished in 167.71 seconds. The grader counted 12 correct, two wrong and six withheld. It rejected "The Nile River" for "Nile" and "south tank" for "south". I kept the original keys and scores. I used these cases to check file handling and grading across families, so I wouldn't use the score to estimate performance on new questions.

## Training recipe checks

The [Halo GPT-OSS cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook) describes several layouts and training objectives. These runs used offline action groups, with all four rewards supplied before training. They required no online rollout server. The [training command](../release/REPRODUCE.md) resolves the dataset and policy template for this task.

- **Base and hardware.** All seven training runs used the same 20B BF16 revision, Halo 1.3.1 and eight B200s per node. The loaded layers used grouped matrix multiplication, four experts per rank and top-four routing. The trainer used FlashAttention 4 and retained the pretrained attention sinks. The rank-32 adapters targeted the query and value projections only. The frozen experts require no adapter merge.
- **Supervision.** The policy template has SHA-256 `e3b2abb21eebd7612a55bce19d3b246b4eeba752099e6877b4d230467bfddbd8`. SFT consumed precomputed token IDs and labels. Only the closed final-channel marker, action and return token contributed to the loss. The reader verified 11,111 rows including 11 long maths inputs. The first batch probe in each SFT run found seven supervised tokens in the sampled row. The trainer and all six live runs agreed on the template digest. The [serving comparison](writeup-draft.md#where-the-result-could-fail) still has numerical limitations.
- **Router.** All arms used `moe_balancing: none`. SFT had router logits off. Offline GRPO requested router logits, which cost memory, but computed the objective from action log probabilities without adding the model's router loss. The checkpoint's 0.9 coefficient was inactive. No expert balancing was applied.
- **Regularization.** The SFT adapter modules logged dropout probability 0.05. The offline GRPO trainer zeroed it after wrapping the model, including in R-z. Keep the original trainer defaults when reproducing these runs. Matching dropout across methods would require a separate experiment.
- **Clipping.** The threshold was 1.0 for all seven runs. The global L2 norm before clipping exceeded it on 19, 13 and 19 of 348 SFT updates for seeds 0, 1 and 2. For R-m the counts were 0, 4 and 0 of 1,390. R-z crossed it twice in 1,390 updates at seed 0. I counted each step in the retained history once and checked each fraction against its final optimizer receipt. These [counts and step IDs](training-checks.json) measure threshold crossings, not the change in parameter values.
- **Recovery.** The three SFT runs finished at 348 updates each. The three R-m runs and the single R-z run finished at 1,390 each. R-m seed 0 resumed from 1,325 after reaching 1,335. The ten replayed steps count once in the final history.

## Interpreting timing and shutdown

Triton compiled kernels during inference in all six vLLM runs. The reported times include that work. A server that has already compiled those kernels may run faster.

The base runs at generation seeds 20261211 and 20261212 and the short base rehearsal logged `EngineDeadError` during server teardown after request processing completed. All three had complete decision files and verified scores. The live summaries use the original receipts. The December 12 adapter rehearsal changed 15 action choices. The December 13 repeats are reported separately above.
