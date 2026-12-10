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

Text between the tables stays too.

<!-- chreq:study-b:start -->
**Pinned versions**

- Corpus: structlog at `abc123def456`
- Retrieval config: `ast-hybrid`
- Packages: numpy 2.4.6, python 3.11.9, rank-bm25 0.2.2, sentence-transformers 6.3.0, torch 2.15.0, transformers 5.24.1
- claude-main: `claude-fixture-1` (anthropic), quant –, 3 runs on 2026-12-03 at `3333333`
- local-main: `qwen-fixture:30b` (ollama), quant Q4_K_M, 3 runs on 2026-12-04 at `4444444`

| Model | Quant | Bug catch | Spread across runs | Context-dependent catch | Spread across runs | False alarms | Unlabeled | Real extra bugs | Citation validity | Schema failures | Repaired | Completion | Latency p50 / p95 | Tokens in / out per review | Cost per review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `claude-fixture-1` | – | 5/6 (83%) | 1, 2, 2 of 2 | 2/3 (67%) | 0, 1, 1 of 1 | 1/8 (12%) provisional | 1 of 3 unmatched | 1/8 (12%) | 21/24 (88%) | 0/9 (0%) | 0/0 (n/a) | 9/9 (100%) | 12.0 s / 18.0 s | 7400 / 840 | $0.0348 |
| `qwen-fixture:30b` | Q4_K_M | 1/6 (17%) | 0, 1, 0 of 2 | 0/3 (0%) | 0, 0, 0 of 1 | 6/7 (86%) | 0 of 6 unmatched | 0/7 (0%) | 15/21 (71%) | 2/9 (22%) | 1/2 (50%) | 8/9 (89%) | 34.0 s / 52.0 s | 7600 / 1140 | $0.0000 |

Catches are pooled over runs; the spread lists each run's catches. False alarms are unmatched findings labeled invalid in the adjudication pass, over all verified findings. A rate marked provisional still has unlabeled unmatched findings, which are not counted as false alarms. Real extra bugs are unmatched findings labeled valid.

Adjudication labels that match no finding in these results (1): `0123456789ab`.

<!-- chreq:study-b:end -->

Text below the table stays too.
