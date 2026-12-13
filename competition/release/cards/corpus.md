---
language:
- en
configs:
- config_name: passages
  data_files:
  - split: train
    path: corpus/passages.jsonl
  default: true
- config_name: supporting-paragraphs
  data_files:
  - split: train
    path: corpus/supporting_paragraphs.jsonl
- config_name: missing-titles
  data_files:
  - split: train
    path: corpus/missing_titles.jsonl
dataset_info:
- config_name: passages
  features:
  - name: attribution
    dtype: string
  - name: license
    dtype: string
  - name: passage_id
    dtype: string
  - name: provenance
    struct:
    - name: article_id
      dtype: string
    - name: paragraph_id
      dtype: string
    - name: pools
      list: string
    - name: revision
      dtype: string
    - name: snapshot
      dtype: string
    - name: source
      dtype: string
  - name: text
    dtype: string
  - name: title
    dtype: string
---
# Wikipedia and HotpotQA retrieval pool

White Circle Halo Competition · Retrieval dataset card

The pooled BM25 index covers 400,000 passages with 889,111 indexed terms. Each lookup searches the entire collection. The retriever has no per-question shortcut. The deployed reader receives up to five passages under a total evidence budget of 1,500 tokens.

| Passage source | Count |
|---|---:|
| Seeded background Wikipedia | 306,170 |
| HotpotQA paragraphs, including distractors | 25,459 |
| TriviaQA-associated Wikipedia | 65,142 |
| SimpleQA-associated Wikipedia | 3,121 |
| Shared TriviaQA and SimpleQA pages | 108 |

English Wikipedia comes from `wikimedia/wikipedia`, configuration `20231101.en`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. The HotpotQA distractor paragraphs come from `hotpotqa/hotpot_qa` at `1908d6afbbead072334abe2965f91bd2709910ab`. Associated Wikipedia titles come from TriviaQA evidence and SimpleQA source references. Keep the title, source revision, attribution URL and license on each record. Retain the original source notices and document passage splitting and indexing as transformations. Review redistribution terms for each source before publishing the pooled files.

The index and corpus share manifest SHA-256 `3491549822a2b736cb01c1a633e1b5f717a58e39e8312ab34f4757690b865bd3`. Load them together and verify file hashes before retrieval. Page selection used question-associated titles across partitions. Missing titles, ambiguous matches and query failures can all lower retrieval recall. The collection measures search within this pool and does not approximate unrestricted live search.

## Package layout

Place `corpus/` and `index/` together inside the evaluation package's `retrieval/` directory. The files include text, source records, tokenizer, byte offsets, vocabulary and the sparse BM25 index. All policies use the same fixed pool. A successful query incurs one lookup even if reading the retrieved evidence fails.

## Source notices

The [HotpotQA authors](https://hotpotqa.github.io/) distribute their questions and processed paragraphs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This project selects records, changes the format and adds task-specific annotations or retrieval indices. Preserve the attribution and share-alike terms on covered material. The [TriviaQA authors](https://nlp.cs.washington.edu/triviaqa/) disclaim ownership of the collected questions and documents. The [Hub metadata](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. No blanket license is asserted for third-party material.

Retain page-level credits for Wikipedia contributors and the [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). Some articles were split into multiple passages. The third-party article licenses continue to apply.
