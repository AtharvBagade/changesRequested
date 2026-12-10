# Fixture README

Text above the table stays as it is.

<!-- chreq:study-a:start -->
**Pinned versions**

- Corpus: structlog at `abc123def456`
- Embedding model: `fake/embedder`
- Reranker (A5): `fake/reranker`
- Retrieved per case: k = 8
- Packages: numpy 2.4.6, python 3.11.9, rank-bm25 0.2.2, sentence-transformers 6.3.0, torch 2.15.0, transformers 5.24.1
- Runs: A1 2026-12-01 at `1111111`, A2 2026-12-01 at `1111111`, A5 2026-12-02 at `2222222`

#### Held-out cases

| Config | Chunker | Retriever | Cases | hit@5 | hit@8 | MRR | recall@8 | Avg tokens | Mean latency | Index build |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | naive | vector | 3 | 1/3 (33%) | 2/3 (67%) | 0.39 | 2/4 (50%) | 1600 | 0.020 s | 4.81 s |
| A2 | ast | vector | 3 | 3/3 (100%) | 3/3 (100%) | 0.78 | 4/4 (100%) | 1200 | 0.020 s | 5.10 s |
| A3 | ast | bm25 | missing | – | – | – | – | – | – | – |
| A4 | ast | hybrid | missing | – | – | – | – | – | – | – |
| A5 | ast | hybrid_rerank | 3 | 3/3 (100%) | 3/3 (100%) | 0.83 | 4/4 (100%) | 1250 | 0.450 s | 5.30 s |
| A6 | naive | hybrid | missing | – | – | – | – | – | – | – |

#### Tuning cases

| Config | Chunker | Retriever | Cases | hit@5 | hit@8 | MRR | recall@8 | Avg tokens | Mean latency | Index build |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | naive | vector | 2 | 1/2 (50%) | 1/2 (50%) | 0.25 | 1/3 (33%) | 1600 | 0.020 s | 4.81 s |
| A2 | ast | vector | 2 | 1/2 (50%) | 2/2 (100%) | 0.56 | 2/3 (67%) | 1125 | 0.020 s | 5.10 s |
| A3 | ast | bm25 | missing | – | – | – | – | – | – | – |
| A4 | ast | hybrid | missing | – | – | – | – | – | – | – |
| A5 | ast | hybrid_rerank | 2 | 2/2 (100%) | 2/2 (100%) | 0.62 | 3/3 (100%) | 1155 | 0.455 s | 5.30 s |
| A6 | naive | hybrid | missing | – | – | – | – | – | – | – |

<!-- chreq:study-a:end -->

Text below the table stays too.
