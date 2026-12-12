# Reproducing the selected policy

The release candidate uses one offline GRPO adapter. The BF16 model generates all answers and interventions. The adapter chooses one of four actions by teacher-forced completion scoring. In the base condition the unmodified model also chooses the action. Each policy has its own calibration file. The primary operating threshold is 0.75.

## Prepare the data

Use a scratch directory outside the checkout. Stage the client and model separately. The source build used Linux, Python 3.12, huggingface-hub 1.21.0, pyarrow 23.0.1, bm25s 0.3.8, tokenizers 0.23.1, scipy 1.16.3, numpy 2.3.5 and tqdm. The following command uses public Hub reads with implicit authentication disabled. Set aside space for the full English Wikipedia snapshot if using the optional index build.

```sh
python -m competition.release.rebuild --sources "$SCRATCH/sources" --output "$SCRATCH/rebuilt" --with-index
```

Omit `--with-index` for just the splits. Pass `--offline` with a populated sources directory to avoid downloads. The tool checks the registered output hashes. The original splits use title components, filtering and deterministic ordering. Reordering parquet inputs or substituting a newer dataset revision can change the results. Source reconstruction helps audit the inputs. The full matched training export, calibration and adapter still have to be supplied separately. See [source notes](SOURCES.md).

## Train

Use the Halo Blackwell 1.3.1 training image with a local snapshot of the [pinned base and tokenizer](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e). Mount the checkout at /workspace, put it first on PYTHONPATH and run from there. Use the export directory containing manifest.json, audit.jsonl, sft.jsonl and grpo.jsonl. The selected recipe uses one node with eight B200s.

```sh
python -m competition.release.train --export /data/export --run-root /scratch/selected
```

Add `--dry-run` to verify token boundaries, reward order, population, hashes and the resolved launch without allocating a training worker. Use a fresh root for the real launch. When Git metadata is absent, pass the full source revision with `--source-commit`. The wrapper resolves [the recipe](../verification/smoke/mean_center.yaml) against the real data and starts the distributed Halo worker via the same [launch path](../verification/training/launch.py). The retained adapters are outside the rotating optimizer checkpoints. The measured run resumed from a verified optimizer checkpoint following preemption. New training can differ numerically. Use the exact selected weights and matching calibration to reproduce the reported evaluation.

## Evaluate

Follow the offline client and serving instructions below to stage the Linux client and public BF16 model snapshot. Mount the inputs under /data. The test directory holds questions.jsonl and gold.jsonl, and retrieval holds corpus/ and index/. The package root holds base.json and mean_center-final.json. The adapter directory holds adapter_model.safetensors and adapter_config.json. Use a separate fresh serving container for each invocation and writable scratch for kernel caches. The online service is loopback only. It serves one model on one B200. The [inventory](package-sha256.json) gives the exact hashes of the training and evaluation files. Check these before launch. The wrapper checks model and calibration hashes and invokes the same eval.judge module as the measured commands.

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

Use base and mean_center-final for POLICY, each with SEED set to 20261210, 20261211 and 20261212. Keep the separate policy seed at zero. Grading keys are read after decisions. Each invocation produces its own outputs. No cached predictions enter this command. The [verifier](../verification/replication/live_summary.py) checks the receipts, IDs, physical costs and means. Use the same command with `--cohort fresh`, a separate output root and independently generated fresh files under /data/fresh for the maths diagnostic.

## Verify the six results

Keep each directory under `/scratch/test/<generation seed>/<policy>`. Run the following once after all six evaluations finish. The verifier reads each decision again, including forced abstentions. It rejects a missing seed, changed input hash, unknown usage or inconsistent release and cost totals.

```sh
/bundle/client/bin/python -m competition.verification.replication.live_summary --root /scratch/test --questions /data/test/questions.jsonl --gold /data/test/gold.jsonl --split test --out /scratch/live-test.json
```

Each baseline and adapter result is the arithmetic mean of its three complete run utilities. The fresh maths diagnostic uses generation seed 20261210 only. Keep it separate from the primary means. Generation is stochastic and hardware scheduling can change the first answers even under matching seeds. A paired comparison of policies on the same stored first answers answers a different question.

## Source and timing boundaries

The unmodified competition base predates this evaluator. When working from that tree, stage the released evaluation source separately, for example at /bundle/evaluator, and put it first on PYTHONPATH. Keep the same evaluator for both model conditions. The baseline is the unadapted BF16 model with its own calibration. Changing the Halo source while retaining an active policy adapter would answer a different question.

The measured jobs invoked the underlying eval.judge module directly, with per-worker scratch paths and the remaining allocation timeout. The portable wrapper resolves those paths and grants a 7,200-second ceiling. Reported times come from the evaluator. Container placement, input staging and transfers are separate. Only the aggregate logs and hashes are part of the result documentation. The scorer must generate its own responses on every run.

## Offline client

Use the pinned vLLM serving image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1, a single B200, the base snapshot in the HF_HOME cache and a writable scratch mount. During preparation, build the pinned client wheel bundle on the staging host with python -m competition.verification.judge_client --cache /scratch/wheels --output /scratch/client.tar. Mount the archive in the image and use bash competition/verification/prepare-judge-client.sh /data/client.tar "$CLIENT_SHA256" /bundle/client with the archive digest. Mount the prepared client and checkout, preserve the image's Python path with /workspace first, and disconnect the network for evaluation. The timed execution reads the staged package and writes only to scratch.
