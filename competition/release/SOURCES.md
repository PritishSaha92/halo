# Data provenance and distribution review

The cards record the revisions and transformations. Preserve all upstream attribution, provenance, license and modification notices. A Hub tag alone cannot resolve all rights in underlying text. This review records source evidence and open issues before redistribution.

| Component | Evidence and remaining work |
|---|---|
| Model and tokenizer | The [BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16) lists Apache 2.0. Preserve the model notices and distinguish the decision adapter from the unmodified answerer. |
| TriviaQA | The [authors](https://nlp.cs.washington.edu/triviaqa/) disclaim ownership of the questions and documents. The [Hub card](https://huggingface.co/datasets/mandarjoshi/trivia_qa) shows an unknown license. Confirm the basis for redistributing these texts in training prompts and evaluation data before making either public. |
| HotpotQA | The [authors](https://hotpotqa.github.io/) identify [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the dataset and processed Wikipedia. Preserve attribution and downstream license terms, and identify splitting and passage transformations. |
| Other Wikipedia excerpts | Keep page titles, source URLs, article revision provenance and license fields. Check the [source snapshot](https://huggingface.co/datasets/wikimedia/wikipedia) and [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) before distributing the pooled corpus. |
| Mathematics | [MATH](https://github.com/hendrycks/math) and its [training mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math) list MIT. Retain notices and check provenance of individual contest problems. The [MATH-500 card](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) identifies it as a subset. Confirm terms applicable to the evaluation subset. |
| SimpleQA | The [mirror](https://huggingface.co/datasets/basicv8vc/SimpleQA) lists MIT. Keep the transfer cohort distinct from primary evaluation and review upstream notices before any release. |

A reproducible [local reconstruction](rebuild.py) is available for auditing the split and retrieval inputs. It does not confer redistribution rights or resolve any competition requirement for public data. Keep publication pending until the data review is complete.

## Assembly from snapshots

Use clean snapshot directories named `model`, `training`, `evaluation` and `corpus` below one directory. Use the exact revisions associated with the submission. With Python 3.12 from the checkout root, run the following before mounting the output at `/data`.

```sh
python -m competition.release.assemble "$SNAPSHOTS" "$SCRATCH/data"
```

The command copies only the 20 evaluation inputs and four training files listed in [the inventory](package-sha256.json). It verifies size and SHA-256, excludes saved decisions and requires a new destination. The serving image, client and base model snapshot are separate. See [reproduction](REPRODUCE.md).

## Alternative source-linked input format

This procedure is for the version with upstream IDs in place of TriviaQA source questions. It requires a matching linked package with `export/` and `test/` subdirectories. The normal full snapshots need no such step. With the pinned source reader dependencies installed, stage the upstream files once, outside timed inference.

```sh
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download mandarjoshi/trivia_qa --repo-type dataset --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f --include 'rc.wikipedia/*.parquet' --local-dir "$SCRATCH/trivia"
python -m competition.release.restore_questions "$LINKED" "$SCRATCH/trivia/rc.wikipedia" "$SCRATCH/restored"
```

Use the restored `export/` under the training snapshot and `test/` under the evaluation snapshot. Keep the other files identical. A missing ID, wrong number of shards or changed output digest invalidates the build. This route replaces source questions and corresponding grading keys. Candidate answers are still model outputs. It does not address rights in any other material or establish organizer acceptance of linked inputs.
