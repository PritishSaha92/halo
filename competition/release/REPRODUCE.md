# Reproduce the live evaluation

To check the published score, run the prompted base and the released adapter on the same 1,500 questions at three generation seeds. Each of the six runs needs one B200. You can skip training and use the supplied Wikipedia index.

The frozen BF16 model writes every answer. For the base run it also picks an action. For the trained run the adapter takes over just that choice. The evaluator scores all four complete action responses and takes the one with the highest summed log probability. Each policy uses its own calibration file and the same release threshold of 0.75.

## Prepare the data

Start with [assembly from the four snapshots](SOURCES.md#assembly-from-snapshots). The commands restore the TriviaQA text, verify the inputs against the [file inventory](package-sha256.json) and write the assembled directory to `$SCRATCH/data`. Mount that directory at `/data`.

| Under `/data` | Contents |
|---|---|
| `test/` | Questions in `questions.jsonl` and grading keys in `gold.jsonl` |
| `retrieval/` | The paired `corpus/` and `index/` directories |
| `adapter/` | `adapter_model.safetensors` and `adapter_config.json` |
| Package root | `base.json` and `mean_center-final.json` for calibration |

Stage the [frozen BF16 model and tokenizer](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) in the serving container's `HF_HOME` cache before disconnecting the network. Both policies use that revision.

## Offline client

On the staging host, run this command from the checkout root. Keep the SHA-256 digest it prints.

```sh
python -m competition.verification.judge_client --cache /scratch/wheels --output /scratch/client.tar
```

Use `cr.hf.co/whitecircle/halo:vllm-0.32.0-1.3.1` for serving. If the pull fails, use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`. I used the ECR image for the scored runs. Both registries returned the same manifest on December 13.

Mount the archive at `/data/client.tar`, set `CLIENT_SHA256` to the recorded digest and choose a new client directory. Run the installer once during preparation.

```sh
bash competition/verification/prepare-judge-client.sh /data/client.tar "$CLIENT_SHA256" /bundle/client
```

For each evaluation, start a fresh serving container. Mount the prepared client at `/bundle/client`, the checkout at `/workspace` and writable storage at `/scratch` for outputs and kernel caches. Put `/workspace` first on `PYTHONPATH` and keep the image's other entries. Run from `/workspace` with external networking disabled. The evaluator talks to vLLM over loopback.

## Evaluate

For each row below, run the command once for each value of `SEED`. The adapter's training seed stays at zero.

| `POLICY` | Generation seeds |
|---|---|
| `base` | 20261210, 20261211, 20261212 |
| `mean_center-final` | 20261210, 20261211, 20261212 |

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

The wrapper checks the model and calibration hashes. Each run generates fresh answers and saves decisions before grading. Keep the six output directories together for verification.

## Verify the six results

The [verifier](../verification/replication/live_summary.py) rereads each decision, including forced abstentions. It checks question IDs, input hashes, recorded usage, releases and costs. A missing seed or inconsistent total stops verification.

```sh
/bundle/client/bin/python -m competition.verification.replication.live_summary --root /scratch/test --questions /data/test/questions.jsonl --gold /data/test/gold.jsonl --split test --out /scratch/live-test.json
```

Compare the output with the [original six runs](../results/README.md). Each policy's reported score is the arithmetic mean of its three run utilities. Generation and hardware scheduling can change individual answers even at the same seed. The [rehearsal](../results/rehearsal.md) shows what changed on a full rerun.

## Source and timing boundaries

The original runs called `eval.judge` directly with a scratch directory and the time remaining on each worker. The portable wrapper calls the same module, resolves the paths and sets a 7,200-second limit. The recorded times include evaluator startup through grading. They exclude placement, input preparation and transfers.

The unmodified Halo base commit predates this evaluator. To run from that tree, stage the released evaluation source separately, for example at `/bundle/evaluator`, and put that path first on `PYTHONPATH`. Use the same evaluator for both policies. For the baseline, leave the adapter off and use the base calibration.

## Try fresh questions

For the separate maths check, add `--cohort fresh`, use generation seed 20261210 and point `--output` at a new directory outside `/scratch/test`. The [fresh question guide](../results/rehearsal.md#bring-your-own-questions) gives the two file formats for `/data/fresh` and explains how to specify acceptable answers.

## Train

To repeat training on one node with eight B200s, use `cr.hf.co/whitecircle/halo:blackwell-1.3.1` or its mirror `public.ecr.aws/whitecircle/halo:blackwell-1.3.1`. Mount the checkout at `/workspace`, put it first on `PYTHONPATH` and run from there. Use the same local base and tokenizer snapshot. The assembled `/data/export` directory must contain `manifest.json`, `audit.jsonl`, `sft.jsonl` and `grpo.jsonl`.

```sh
python -m competition.release.train --export /data/export --run-root /scratch/selected
```

For a preflight, add `--dry-run` and choose a separate run root. It checks hashes, token boundaries, reward order, example counts and the resolved configuration before allocating a training worker. If you mounted a Git archive without its history, pass the full source revision with `--source-commit`.

The wrapper fills in [the recipe](../verification/smoke/mean_center.yaml) and starts the [distributed Halo worker](../verification/training/launch.py). It saves inference adapters separately from rotating optimizer checkpoints. The original training run resumed from a verified checkpoint after preemption. New weights can differ numerically, so use the released adapter and its matching calibration to check the reported evaluation.

## Rebuild the source splits or index

This optional audit starts from the upstream data. It needs Linux, Python 3.12, huggingface-hub 1.21.0, PyArrow 23.0.1, bm25s 0.3.8, tokenizers 0.23.1, SciPy 1.16.3, NumPy 2.3.5 and tqdm. Allow space for the full English Wikipedia snapshot if rebuilding the index.

```sh
python -m competition.release.rebuild --sources "$SCRATCH/sources" --output "$SCRATCH/rebuilt" --with-index
```

Omit `--with-index` to rebuild only the splits. Pass `--offline` if the source directory is already populated. The tool checks output hashes because changing the order of the Parquet files or their revision can alter the splits. You still need the snapshots for the training export, adapter and calibration.
