# When should a language model verify its answer?

**ft-gpt-oss** on `unsloth/gpt-oss-20b-BF16`
Team lead: @PritishSaha92
Intended public branch: `submission`

## What changed

I trained an adapter to make one decision after gpt-oss proposes an answer. Should it keep the answer, check it, search for evidence or abstain? The frozen model still writes every answer. I used Halo offline GRPO with all four action utilities. Following [Liu et al. (Dr. GRPO)](https://arxiv.org/abs/2503.20783), I subtracted the group mean without dividing by the reward standard deviation. I kept Halo’s length treatment.

## Live result

Mean utility increased from 0.06725336666666666 to 0.29036307777777776 on one B200 per invocation. Each policy saw the same 1,500 questions with generation seeds 20261210, 20261211 and 20261212. The release threshold was 0.75. The [run summaries](results/live-test.json) include each measured point, hashes, usage and elapsed time. The comparison with the prompted base alone cannot identify the effect of the optimizer. Results depend on the specified error and intervention costs.

## Reproduce

Download the [pinned snapshots](release/SOURCES.md#assembly-from-snapshots). Restore the TriviaQA rows by upstream ID and check the file hashes. Stage the [offline package](release/REPRODUCE.md). Set POLICY to `base` or `mean_center-final` and SEED to a generation seed.

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

## Sources and platforms

The [source notes](release/SOURCES.md) and cards cover model, question and corpus provenance. Hugging Face Jobs ran the BF16 branch generator. On Modal, the overnight replication used 107 min 54 s on eight B200s and 19 min 1 s on one B200. The six live evaluations each used one B200. Nebius Token Factory ran `openai/gpt-oss-120b` on 578 calibration alias cases. Those grades affected training rewards through calibration. The manifest lists the coding agents.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PritishSaha92, 2026-12-10
