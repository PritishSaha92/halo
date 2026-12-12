# Live command rehearsal and fresh question format

I repeated the evaluation on one B200 with networking disabled, using the same adapter, calibration, base model, tokenizer, questions and index. I staged the inputs without previous predictions and installed the client from a local wheel bundle. The evaluator had no Hub, GitHub or grading-service keys. This checks whether the command works once the files are in place. Public download access needs a separate check.

## Full rerun at generation seed 20261210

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

Although both runs returned the same number of correct and wrong answers, the top action changed on 15 decisions. All 1,374 eligible prompts had matching token hashes and action token IDs. The remaining 126 attempts forced abstention. On the 15 changes, the original gap between the two highest action scores had a median of 0.191 and a maximum of 1.026.

Four correct answers were withheld on the rerun, while four previously withheld answers were released correctly. The same 46 decisions were wrong. The small increase in utility comes entirely from two fewer lookups and 1,523 fewer extra tokens, or (2 × 0.05 + 1,523 × 0.00005) / 1,500.

After accounting for the different template and adapter paths, the two deployments had identical recorded settings. I haven't isolated the source of the score differences. I kept the original measurement in the [three-seed comparison](README.md) and report this repeat separately.

| Rehearsal output | SHA-256 |
|---|---|
| Receipt | `67c14527f86c9bc547ae909fa5e98a80912ea3b0403de75a33109c4d0ad41409` |
| Score | `4436eaf32f4f3eb185f1665082d2c8b08dea786984733e18a0d7fac509f90246` |
| Decisions | `97a08f52ea7ca7e281f9c88eaa59dc3cf2e4fabe4a78a674412219d12035b295` |

## Bring your own questions

Use a separate copy of the [assembled data](../release/SOURCES.md) at `/data`. Replace only the two files under `fresh/`. Keep the original primary files intact. Use new IDs and disjoint questions. Predeclare acceptable answers before generating any responses. UTF-8 JSON Lines requires one object per line. The optional `split` field is `fresh`.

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

The base smoke test used 16 answerable application examples and four format examples, including the three above. All 20 completed in 167.71 evaluator seconds. The automated grader marked 12 right, two wrong and six withheld. Its two misses were "The Nile River" versus "Nile" and "south tank" versus "south". These natural-language variants expose strict matching limitations. The keys and scores were retained as run. This small diagnostic checks file handling across families. It supplies no estimate of independent generalization.

## Training recipe checks

The [Halo GPT-OSS cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook) describes several layouts and training objectives. These runs used offline action groups, with all four rewards supplied before training. They required no online rollout server. The [training command](../release/REPRODUCE.md) resolves the dataset and policy template for this task.

- **Base and hardware.** All seven training runs used the same 20B BF16 revision, Halo 1.3.1 and eight B200s per node. The loaded layers used grouped matrix multiplication, four experts per rank and top-four routing. The trainer used FlashAttention 4 and retained the pretrained attention sinks. The rank-32 adapters targeted the query and value projections only. The frozen experts require no adapter merge.
- **Supervision.** The policy template has SHA-256 `e3b2abb21eebd7612a55bce19d3b246b4eeba752099e6877b4d230467bfddbd8`. SFT consumed precomputed token IDs and labels. Only the closed final-channel marker, action and return token contributed to the loss. The reader verified 11,111 rows including 11 long maths inputs. The first batch probe in each SFT run found seven supervised tokens in the sampled row. The trainer and all six live runs agreed on the template digest. The [serving comparison](writeup-draft.md#where-the-result-could-fail) still has numerical limitations.
- **Router.** All arms used `moe_balancing: none`. SFT had router logits off. Offline GRPO requested router logits, which cost memory, but computed the objective from action log probabilities without adding the model's router loss. The checkpoint's 0.9 coefficient was inactive. No expert balancing was applied.
- **Regularization.** The SFT adapter modules logged dropout probability 0.05. The offline GRPO trainer zeroed it after wrapping the model, including in R-z. Keep the original trainer defaults when reproducing these runs. Matching dropout across methods would require a separate experiment.
- **Clipping.** The threshold was 1.0 for all seven runs. The global L2 norm before clipping exceeded it on 19, 13 and 19 of 348 SFT updates for seeds 0, 1 and 2. For R-m the counts were 0, 4 and 0 of 1,390. R-z crossed it twice in 1,390 updates at seed 0. I counted each step in the retained history once and checked each fraction against its final optimizer receipt. These [counts and step IDs](training-checks.json) measure threshold crossings, not the change in parameter values.
- **Recovery.** The three SFT runs finished at 348 updates each. The three R-m runs and the single R-z run finished at 1,390 each. R-m seed 0 resumed from 1,325 after reaching 1,335. The ten replayed steps count once in the final history.

## Interpreting timing and shutdown

All six official vLLM server logs recorded Triton compilation during inference. The evaluator clock includes these costs. The reported elapsed times describe the complete workload on staged inputs. Warm throughput could differ.

The base runs at generation seeds 20261211 and 20261212 and the short base rehearsal logged `EngineDeadError` during server teardown after request processing completed. All three had complete decision files and verified scores. The live summaries use the original receipts. The separate full rehearsal still changed 15 action choices.
