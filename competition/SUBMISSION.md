# When should a language model verify its answer?

**ft-gpt-oss** on `unsloth/gpt-oss-20b-BF16`
Team lead: @PritishSaha92
Intended public branch: `submission`

## What changed

A rank-adapted decision policy chooses ANSWER, CHECK, SEARCH or ABSTAIN after the frozen model generates a candidate. Training observes the costs and outcomes of all four actions. Halo offline GRPO subtracts the group mean while retaining the scale of differences. Only the decision policy receives the adapter. The frozen model supplies every answer, including after verification.

## Live result

Mean utility increased from 0.06725336666666666 to 0.29036307777777776 on one B200 per invocation. Each policy saw the same 1,500 questions with generation seeds 20261210, 20261211 and 20261212. The release threshold was 0.75. The [run summaries](results/live-test.json) include each measured point, hashes, usage and elapsed time. The comparison with the prompted base alone cannot identify the effect of the optimizer. Results depend on the specified error and intervention costs.

## Reproduce

Download the [pinned adapter, training export, evaluation set and corpus](release/SOURCES.md#assembly-from-snapshots). Stage the [offline package](release/REPRODUCE.md). Set POLICY to `base` or `mean_center-final` and SEED to a generation seed.

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

## Sources and platforms

The [source notes](release/SOURCES.md) and cards cover model, question and corpus provenance. Hugging Face Jobs hosted the BF16 branch generator. Modal ran training and evaluation. Nebius Token Factory served `openai/gpt-oss-120b` for calibration alias review. Those grades informed the curves used to derive training rewards. The manifest lists coding agents.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PritishSaha92, 2026-12-10
