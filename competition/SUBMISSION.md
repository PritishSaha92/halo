# When should a language model trust its own answer?

Team lead: @PritishSaha92

[Research write-up](https://huggingface.co/spaces/Pritish92/halo-when-to-verify) · [Interactive demo](https://pritish92-halo-when-to-verify.static.hf.space/explorer.html) · [Agent trajectories](https://huggingface.co/datasets/Pritish92/halo-verification-trajectories) · [X post](https://x.com/PritishSaha92/status/2132162044598362199)

| Track | Model | Public fork branch |
|---|---|---|
| `ft-gpt-oss` | `unsloth/gpt-oss-20b-BF16` | `submission` |

## What changed

I trained an adapter to decide what to do with an answer that gpt-oss has already written. It can keep the answer, ask for a second look, search Wikipedia or abstain. The frozen model writes every answer, including any revision.

For each example I gave Halo's offline GRPO trainer the measured utility of all four actions. I borrowed one idea from [Liu et al. (Dr. GRPO)](https://arxiv.org/abs/2503.20783). I subtracted the group mean without dividing by the reward standard deviation, so a narrow win carried less weight. I kept Halo's treatment of response length.

## Live result

| Policy | Mean utility per question |
|---|---:|
| Prompted base | 0.06725336666666666 |
| Trained policy | 0.29036307777777776 |

I ran each policy on the same 1,500 questions at generation seeds 20261210, 20261211 and 20261212. Each run used one B200. Both policies withheld candidates below 0.75 calibrated confidence. The score charges three points for a wrong answer, so the size of the gain depends on how much a mistake costs. The [live runs](results/README.md) compare complete systems. The [paired study](results/research.md) compares training recipes on the same first answers.

## Reproduce

[Assemble the inputs](release/SOURCES.md#assembly-from-snapshots), then [prepare the offline client](release/REPRODUCE.md#offline-client). Run once per seed with `POLICY=base` and once with `POLICY=mean_center-final`. Set `SEED` to the generation seed each time.

```sh
/bundle/client/bin/python -m competition.release.evaluate --data /data --policy "$POLICY" --generation-seed "$SEED" --output "/scratch/test/$SEED/$POLICY"
```

## Sources and platforms

Hugging Face Jobs generated the candidate answers. On Modal the seed 0 trainers used 678.93 B200 GPU-minutes and development scoring used 11.10. For seeds 1 and 2 the training and scoring workers used 863.2 and 19.02 B200 GPU-minutes respectively, including earlier attempts. On Nebius Token Factory, `openai/gpt-oss-120b` reviewed 578 calibration cases for answer aliases. Those judgments informed training rewards. In separate exploratory reviews of 295 live and 164 paired cases, allowing plausible equivalents narrowed the live gain and left the comparison with SFT unresolved. The [source notes](release/SOURCES.md) cover the models and data.

I designed the study, directed the implementation and chose what to plot. I reviewed the results and figures with the [coding agents](submission.yaml), who wrote and debugged code, ran experiments, prepared figures and helped draft the article. The session export includes redacted prompts, replies, tool calls and results. Some calls and results lack a recorded counterpart. Automated approval reviews have metadata only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PritishSaha92, 2026-12-10
