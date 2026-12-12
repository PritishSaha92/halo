# Wikipedia and HotpotQA retrieval pool

White Circle Halo Competition · Retrieval dataset card draft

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
