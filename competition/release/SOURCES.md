# Data provenance and distribution review

The cards record the revisions and transformations. Preserve all upstream attribution, provenance, license and modification notices. A Hub tag alone cannot resolve all rights in underlying text. This review records source evidence and open issues before redistribution.

| Component | Evidence and remaining work |
|---|---|
| Model and tokenizer | The [BF16 conversion](https://huggingface.co/unsloth/gpt-oss-20b-BF16) lists Apache 2.0. Preserve the model notices and distinguish the decision adapter from the unmodified answerer. |
| TriviaQA | I used [Joshi et al. (2017)](https://arxiv.org/abs/1705.03551), [rc.wikipedia](https://huggingface.co/datasets/mandarjoshi/trivia_qa/tree/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f/rc.wikipedia). The [project page](https://nlp.cs.washington.edu/triviaqa/) says UW does not own the collected questions and documents. The [Hub card](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. The linked snapshots use IDs to restore the original text locally from the pinned source. Third-party rights still apply. |
| HotpotQA | The [authors](https://hotpotqa.github.io/) identify [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the dataset and processed Wikipedia. Preserve attribution and downstream license terms, and identify splitting and passage transformations. |
| Other Wikipedia excerpts | Keep page titles, source URLs, article revision provenance and license fields. Check the [source snapshot](https://huggingface.co/datasets/wikimedia/wikipedia) and [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) before distributing the pooled corpus. |
| Mathematics | [MATH](https://github.com/hendrycks/math) and its [training mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math) list MIT. Retain notices and check provenance of individual contest problems. The [MATH-500 card](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) identifies it as a subset. Confirm terms applicable to the evaluation subset. |
| SimpleQA | The [mirror](https://huggingface.co/datasets/basicv8vc/SimpleQA) lists MIT. Keep the transfer cohort distinct from primary evaluation and review upstream notices before any release. |

A reproducible [local reconstruction](rebuild.py) is available for auditing the split and retrieval inputs. It does not confer redistribution rights or resolve any competition requirement for public data. Keep publication pending until the data review is complete.

## Assembly from snapshots

The two dataset snapshots use TriviaQA IDs. Each training row keeps the model’s proposed answer, confidence and supervision. Restore the questions and grading keys from the pinned upstream files before using the data. The final hash check covers the same bytes used in the experiment.

Run these commands from the checkout root. Use an empty directory outside it for `SCRATCH`. The staging host needs the Hugging Face CLI, Python 3.12 and PyArrow 23.0.1. Keep the model weights for the frozen answerer and the serving environment separate.

```sh
set -eu
SNAPSHOTS="${SCRATCH:?Set SCRATCH}/snapshots"
LINKED="$SCRATCH/linked"
mkdir -p "$SNAPSHOTS/training" "$SNAPSHOTS/evaluation" "$LINKED"
hf download Pritish92/halo-gpt-oss-20b-verification --type model --revision 7d6e97fc8c51fc113430264c5894d5e41e4e4b3e --local-dir "$SNAPSHOTS/model"
hf download Pritish92/halo-verification-training-linked --type dataset --revision 9e606dc1752ac75f6f2356538a9859763bce2e07 --local-dir "$SCRATCH/training"
hf download Pritish92/halo-verification-evaluation-linked --type dataset --revision 4274d30f42e1ac0e18696ce3476a53d52f7e645d --local-dir "$SCRATCH/evaluation"
hf download Pritish92/halo-verification-corpus --type dataset --revision acfa98dd3eb1ba1a06fbe47815d9ce1494c6d3d2 --local-dir "$SNAPSHOTS/corpus"
cp -R "$SCRATCH/training/export" "$LINKED/export"
cp -R "$SCRATCH/evaluation/test" "$LINKED/test"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download mandarjoshi/trivia_qa --type dataset --revision 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f --include 'rc.wikipedia/*.parquet' --local-dir "$SCRATCH/trivia"
python -m competition.release.restore_questions "$LINKED" "$SCRATCH/trivia/rc.wikipedia" "$SCRATCH/restored"
cp -R "$SCRATCH/restored/export" "$SNAPSHOTS/training/export"
cp -R "$SCRATCH/restored/test" "$SNAPSHOTS/evaluation/test"
cp -R "$SCRATCH/evaluation/fresh" "$SNAPSHOTS/evaluation/fresh"
cp "$SCRATCH/evaluation/base.json" "$SCRATCH/evaluation/mean_center-final.json" "$SNAPSHOTS/evaluation/"
python -m competition.release.assemble "$SNAPSHOTS" "$SCRATCH/data"
```

The [restoration step](restore_questions.py) checks six file digests. [Assembly](assemble.py) checks the size and SHA-256 of all 20 evaluation inputs and four training files against [the inventory](package-sha256.json). A missing ID, unexpected shard count or hash mismatch stops the build. Discard any partial output. Use `$SCRATCH/data/export` for training and follow the [evaluation instructions](REPRODUCE.md) for the live run.

This format avoids bundling the original TriviaQA questions and grading keys. It still includes model-generated candidates. Reconstruction alone does not resolve distribution rights or establish organizer acceptance of source-linked data.
