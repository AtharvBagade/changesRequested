# Retrieval and Study A

Study A isolates retrieval. It needs no generation model, so it is cheap, fast and deterministic. Hold the embedding model, top-k and token budget fixed, and vary only the chunker and the retriever.

## Storage

- SQLite holds chunk text and metadata: file, symbol, line range.
- A numpy file holds the vectors, searched by cosine similarity.
- One small local embedding model is fixed in config for every experiment.
- `chreq index <repo> --chunker <name>` writes the index to `indexes/<repo name>/<chunker>/` (`chunks.sqlite` and `vectors.npy`), relative to the working directory, and replaces any index already there. `indexes/` is gitignored.
- Readers locate an index with `index_dir(repo_name, chunker)` from `changesrequested.indexing.build` and load it with `read_store`.
- Only `*.py` files are indexed. Hidden directories, `venv`, `env`, `site-packages`, `node_modules` and `__pycache__` are skipped.
- A chunker is a function `(path, text, settings) -> list[Chunk]`: `path` is the repo-relative POSIX path, line ranges are 1-based and inclusive, and chunks come in file order. Chunkers are registered by name in `CHUNKERS` in `changesrequested.indexing.chunkers`. Naive chunks have `symbol = None`, and an empty or blank file has no chunks.

## Chunkers

**Naive (baseline):** fixed windows of 60 lines with 10 lines of overlap.

**AST chunker** (Python stdlib `ast`), registered as `ast`: `chunk_ast` in `changesrequested.indexing.chunkers.ast_python`.

- One chunk per function, method and class. For a class, the chunk is its header, docstring and method signatures, and each method is its own chunk.
- A module-level chunk holds the docstring and imports.
- Every chunk text starts with a header line giving file path, symbol name and line range, so the embedding sees where the code lives.
- Oversized functions are split on blank lines, with the same header repeated.
- Test linking heuristic: a symbol `foo` in `pkg/a.py` links to tests in `tests/test_a.py` that mention `foo`. The agent uses this to pull related tests.
- Files that fail to parse fall back to the naive chunker.

Contract details:

- Symbols are qualified by their enclosing classes: `now`, `TokenCache`, `TokenCache.refresh`, `TokenCache.Error`. Only defs directly in a module or class body get chunks; nested functions stay in their parent's chunk. Module chunks use the symbol `<module>`. Naive chunks, including fallback chunks, have `symbol = None`, so an AST index's fallback files are the ones whose chunks have no symbol.
- The header is one line: `# file: pkg/auth.py | symbol: TokenCache.refresh | lines 88-131`. Its range is the symbol's whole span, decorators included.
- `start_line` and `end_line` cover the lines whose text is in the chunk verbatim, decorators included. For a split part that is the part's own range. For a class it is the class header, docstring and class-level statements (attributes); method bodies are excluded, so retrieving the outline is not credited as a hit on a method. The outline shows each method and nested class as its signature followed by `...`.
- Module chunks: each contiguous run of top-level statements that are not function or class definitions is one `<module>` chunk. The first run normally holds the docstring and imports; later runs hold constants or a `__main__` block, so no top-level code goes unindexed.
- Oversized means longer than `naive_chunk_lines` (60) source lines, so no verbatim AST chunk is longer than a naive window. A function, method or module run over that is split at blank lines into parts packed up to that size; a stretch with no blank line is cut every `naive_chunk_lines` lines. Class outlines are not split.
- Test linking is computed at read time, so the index needs no extra column: `linked_tests(chunks, chunk) -> list[Chunk]` in the same module returns the chunks of any file named `test_<stem>.py` (leading underscores dropped from the stem, so `_base.py` links to `test_base.py`) that mention the last part of the symbol as a whole word. Module chunks of the test file are skipped, and `<module>` or naive source chunks link to nothing.

## Retrievers

Every retriever implements `retrieve(query, k)` and returns chunks with scores.

- BM25 over chunk text.
- Vector search over embeddings.
- Hybrid: reciprocal rank fusion of the BM25 and vector rankings.
- Optional cross-encoder reranker after hybrid retrieval. Off by default. This is the first thing to cut if the schedule slips.

Contract (`changesrequested.retrieval`):

- `base.Retriever` is a protocol with `retrieve(query: str, k: int) -> list[ScoredChunk]`. It returns at most `k` results, sorted best first. Equal scores break on the lower chunk id, so rankings are reproducible.
- `base.ScoredChunk(chunk_id, chunk, score)`: `chunk_id` is the chunk's row in the index store (its position in `read_store`'s list), which identifies a chunk across retrievers. Scores are comparable only within one retriever.
- Retrievers are built from a loaded index: `chunks, vectors = read_store(index_dir(repo, chunker))`, then `BM25Retriever(chunks)` or `VectorRetriever(chunks, vectors, settings)`.
- `k = 0`, a blank query or an empty index returns `[]`. A negative `k` raises `ValueError`.
- BM25 (`bm25.BM25Retriever`) is `rank_bm25`'s `BM25Okapi` with default parameters. Text and query are tokenized the same way: each `[A-Za-z0-9_]+` word, lowercased, followed by its snake_case and CamelCase parts when it has more than one (`lookupUser` gives `lookupuser`, `lookup`, `user`). It returns only chunks scoring above zero, so it can return fewer than `k`.
- Vector (`vector.VectorRetriever`) embeds the query with `embed` and scores every chunk by cosine similarity. Stored and query vectors are normalized at search time. It returns `min(k, number of chunks)` results.
- Hybrid (`hybrid.HybridRetriever(lexical, dense)`) fuses a BM25 and a vector retriever built from the same index by reciprocal rank fusion: a chunk's score is the sum over the two rankings of `1 / (60 + rank)`, rank 1-based, fused by `chunk_id`. A chunk missing from one ranking gets nothing from it. Each retriever is asked for `max(k, 50)` results before fusing, so a chunk ranked just below `k` in both lists can still win. Ties break on the lower chunk id.
- Rerank (`rerank.RerankRetriever(first, settings, score_fn=cross_encode)`) asks `first` for `max(k, 20)` results (`RERANK_DEPTH`), scores each against the query with the cross-encoder `settings.rerank_model`, and returns the top `k` by that score. Ties break on the lower chunk id. After each `retrieve`, `last_rerank_seconds` holds the wall time of the cross-encoder call alone (0.0 when nothing was reranked), so the latency reranking adds is observable apart from the first stage.
- `factory.make_retriever(name, chunks, vectors, settings, embed_fn=embed, score_fn=cross_encode)` builds `bm25`, `vector`, `hybrid` or `hybrid_rerank` (hybrid, then `RerankRetriever`) and raises `ValueError` for any other name. Study A passes its config's name directly (A5 is `hybrid_rerank`).
- A review uses `factory.retriever_name(settings)`: `settings.retriever` (default `hybrid`), except that `settings.rerank: true` (default false) turns `hybrid` into `hybrid_rerank`. `retriever: hybrid_rerank` works too. `rerank: true` with `bm25` or `vector` is a config error.
- `embed` loads each embedding model once per process and reuses it, and `cross_encode` does the same for the cross-encoder.

## Configs

| Config | Chunker | Retriever | Question it answers |
| --- | --- | --- | --- |
| A1 | Naive (60 lines, 10 overlap) | Vector | Baseline |
| A2 | AST | Vector | Does code-aware chunking help on its own? |
| A3 | AST | BM25 | Is lexical matching strong for code identifiers? |
| A4 | AST | Hybrid (RRF) | Does combining them beat either alone? |
| A5 | AST | Hybrid + cross-encoder rerank | Is reranking worth its latency? |
| A6 | Naive | Hybrid | Control: is the gain from the chunker or from hybrid retrieval? |

## Metrics

Per config: hit@5, hit@8, MRR, recall of relevant symbols at 8, average tokens per retrieved set, and index build time. Report the 30 held-out cases, and show the 10 tuning cases separately. `chreq eval retrieval` computes them; the exact definitions and the results line are in `evals.md` (Study A lines).

## Hypotheses

Write `docs/hypotheses.md` before the first run: one line per config predicting the ranking. The README then reports where the predictions were wrong. A null result, such as AST chunking not beating naive chunking, is a valid finding if the numbers are clean. The commit history must show the hypotheses were committed before the first Study A results.
