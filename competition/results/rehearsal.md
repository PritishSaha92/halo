# Live command rehearsal and fresh question format

A separate network-disabled Linux rehearsal used the same frozen adapter, calibration, base snapshot, tokenizer, question files, index and one B200. The serving input volume contained no prior predictions. The evaluation process had no Hub, GitHub or grading-service keys. The client used a local wheel bundle. This exercises staged inference separately from artifact download and public access.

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

All 1,374 eligible prompt hashes and action token IDs agreed. The other 126 decisions were forced abstentions. The top-ranked action changed 15 times. The original median top-two score gap on those 15 was 0.191, with a maximum of 1.026. Four correct releases became withheld and four withheld answers became correct releases. The same 46 decisions were wrong. Two fewer lookups and 1,523 fewer extra tokens account for the entire utility difference, (2 × 0.05 + 1,523 × 0.00005) / 1,500.

Both deployments used identical recorded settings after normalizing the template and adapter locations. The exact source of numerical differences remains unresolved. This check does not imply identical decisions on repeated executions or reproducibility on other engines. It contributes no additional seed to the [original comparison](README.md).

| Rehearsal output | SHA-256 |
|---|---|
| Receipt | `67c14527f86c9bc547ae909fa5e98a80912ea3b0403de75a33109c4d0ad41409` |
| Score | `4436eaf32f4f3eb185f1665082d2c8b08dea786984733e18a0d7fac509f90246` |
| Decisions | `97a08f52ea7ca7e281f9c88eaa59dc3cf2e4fabe4a78a674412219d12035b295` |

## Bring your own questions

Use a separate copy of the [assembled data](../release/SOURCES.md) at `/data`. Replace only the two files under `fresh/`. Keep the original primary files intact. Use new IDs and disjoint questions. Predeclare acceptable answers before generating any responses. UTF-8 JSON Lines requires one object per line. The optional `split` field is `fresh`.

For factual questions, list acceptable variants in `aliases` alongside the canonical `answer` before inference. For example, if both “United States” and “USA” are valid, put one in `answer` and the other in `aliases`. Multi-hop grading uses normalized exact match against the single reference, so specify the desired answer form in the question. Keep keys separate and unchanged once generation starts.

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

The base smoke test used 16 answerable application examples and four format examples, including the three above. All 20 completed in 167.71 evaluator seconds. The automated grader marked 12 right, two wrong and six withheld. Its two misses were “The Nile River” versus “Nile” and “south tank” versus “south”. These natural-language variants expose strict matching limitations. The keys and scores were retained as run. This small diagnostic checks file handling across families. It supplies no estimate of independent generalization.
