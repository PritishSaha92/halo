# Choosing when to verify an answer

The adapter makes one decision after gpt-oss-20b proposes an answer. It chooses whether to keep it, check it, search for evidence or abstain. The base model handles all the writing.

- [Read the article](../results/writeup-draft.md) for a worked example and the main findings.
- [Try a decision](../results/explorer.html) by opening the downloaded HTML file in a browser. All 24 cases run offline.
- [Reproduce the live comparison](REPRODUCE.md) with the released adapter and the prompted base.
- [Check the six runs](../results/README.md) or [compare the training recipes](../results/research.md) on the same first answers.

The [assembly guide](SOURCES.md#assembly-from-snapshots) explains how to restore TriviaQA questions by ID. The [file inventory](package-sha256.json) gives the expected hashes for the 20 evaluation inputs and four training files.
