# Evals: Study B and reproducibility

Every number in the README must be regenerable from files in the repo with one command.

## Study B: model comparison

Study B runs the full review graph on the seeded bugs with the best retrieval config from Study A fixed, and varies only the model. Crossing the studies only at the end gives a handful of data points instead of a grid nobody can interpret.

**Models:** one Claude model, one Gemini model, and one ~30B open model served locally. They are listed in `config.yaml`; a model whose key is not set is skipped and reported. Pick the tiers once, before the first run, and do not change them mid-study. Record the exact model id, quantization and date in every results line.

**Held constant:** prompts, graph, retrieved context, temperature (0 or the lowest the provider allows), token budgets, and the 15 bugs plus 5 clean diffs. Run each case 3 times and report the spread.

## Metrics

| Metric | How it is measured | What it shows |
| --- | --- | --- |
| Bug catch rate | A finding in the bug's file within 3 lines of its range counts as a catch. Report as counts, e.g. 11/15 | Core quality |
| Context-dependent catch rate | Same, on the `needs_context: true` bugs only | Whether retrieval plus the model works |
| False-alarm rate | Findings that match no seeded bug and were judged invalid, divided by all findings | Reviewer noise |
| Citation validity | Share of cited files, lines and evidence ids that exist, counted before the verifier drops anything | Hallucinated grounding |
| Schema-failure rate | Outputs failing validation on the first try, and how many the repair attempt saved | Structured-output reliability |
| Graph completion rate | Runs that reach `render` without a fallback flag | Agent robustness |
| Latency | p50 and p95 seconds per review | Practical speed |
| Tokens and cost | Tokens in and out per review, and cost in dollars (zero for local) | Trade-off |

Retrieval metrics (hit@k, MRR, recall) are defined in `retrieval.md`.

## Matching and judging

- Do not use an LLM judge for the headline metrics. Catch rate, citation validity and schema failures are checked by code.
- The only human step is one adjudication pass: label each unmatched finding as valid or invalid, so a real extra bug is not counted as a false alarm. Store the labels in `evals/adjudication.jsonl` (format below).
- If a judged "comment quality" score is added later, never let a model grade its own output, and hand-check a sample of 20.

### Adjudication

`evals/adjudication.jsonl` (`changesrequested.evals.adjudication`) holds one JSON line per labeled finding:

```json
{"finding": "c0d4d8cf3792", "model_name": "local-main", "case": "b07", "label": "invalid",
 "note": "The cache is cleared in reset(), so this cannot go stale."}
```

- **`finding`:** the 12-hex `id` of an entry in a results line's `unmatched_findings`. The id covers the model name, case, file, line and claim, so one label covers the same finding in every run and rerun.
- **`model_name`, `case`:** must match the finding the id points at, or the label is rejected. They keep the file readable and catch a pasted wrong id.
- **`label`:** `valid` (a real extra bug) or `invalid` (a false alarm). **`note`:** a non-empty reason.
- Every field is required and unknown fields are rejected. A finding labeled twice fails the load. A missing file means nothing is labeled yet.
- A label whose id matches no unmatched finding in the results (for example, a finding a rerun no longer raises) is reported, never silently dropped: `chreq eval unlabeled` prints a warning and `chreq report` lists it under the Study B table.

`chreq eval unlabeled [--results <file or dir>] [--labels evals/adjudication.jsonl]` lists every unmatched finding in the Study B results that has no label yet, once per id across runs, sorted by model, case, file and line, as `<id>  <model name>  <case>  <file>:<line>  [<severity>] <claim>`. `--results` defaults to `<results_dir>/study_b`; a directory means every `*.jsonl` in it. It ends with `<n> unlabeled of <m> unmatched findings` and exits 0; a labels file that does not load, or a label whose model or case disagrees with its finding, exits 1.

**False-alarm rate** (`adjudication.false_alarms`, added to `study_b_metrics(lines, labels)` as `false_alarm`): unmatched findings labeled `invalid` divided by all verified findings, pooled over runs, so a finding raised in 3 runs counts 3 times, like any other finding. Unmatched findings labeled `valid` are reported over the same total as real extra bugs. Unlabeled unmatched findings are counted separately as `unlabeled` and never as false alarms; while any remain, the rate is `provisional`.

## Cost control

Rough budget is about 15,000 to 25,000 tokens per review, so about 45 reviews per model is on the order of 0.7 to 1.1 million tokens. This is an estimate, not a measurement. Run 3 cases first, read the token counts in the results file, then proceed. Cache every model response.

## Results format

One JSON line per config, case and run in `results/*.jsonl`.

```json
{"study": "B", "config": "ast-hybrid", "model": "<id>", "quant": null, "case": "b07", "run": 2,
 "caught": true, "findings": 4, "dropped": 1, "schema_fail": false, "repaired": false,
 "tokens_in": 7210, "tokens_out": 880, "latency_s": 14.2, "date": "<YYYY-MM-DD>", "commit": "<git sha>"}
```

### Study A lines

`chreq eval retrieval --config <A1..A6> [--cases evals/retrieval_cases.jsonl] [--repo corpora/structlog] [--out <file>]` (`changesrequested.evals.study_a`) scores one config and writes one JSON line per case. The file is replaced on every run; the default is `<results_dir>/study_a/<config>.jsonl`, so rerunning a config replaces its lines and the six configs never mix in one file. It then prints a per-split summary (held-out and tuning) with counts next to percentages.

```json
{"study": "A", "config": "A1", "chunker": "naive", "retriever": "vector", "k": 8,
 "embedding_model": "<id>", "rerank_model": null,
 "versions": {"python": "3.11.9", "numpy": "2.4.6", "rank-bm25": "0.2.2",
              "sentence-transformers": "6.3.0", "torch": "2.15.0", "transformers": "5.24.1"},
 "corpus": "structlog", "corpus_commit": "<pinned sha>",
 "index_chunks": 212, "index_build_s": 4.81, "date": "<YYYY-MM-DD>", "commit": "<git sha>",
 "case": "r017", "kind": "diff", "split": "heldout",
 "hit_at_5": true, "hit_at_8": true, "first_hit_rank": 2, "rr": 0.5,
 "relevant_found": 1, "relevant_total": 2, "recall_at_8": 0.5, "tokens": 1630, "latency_s": 0.0213,
 "retrieved": [{"file": "src/structlog/_config.py", "symbol": null, "lines": [51, 110]}]}
```

- **Configs:** `study_a.CONFIGS` maps A1 to A6 to a chunker and a `make_retriever` name, as in the table in `retrieval.md`. A5 uses `hybrid_rerank`.
- **Query:** a question case's `query`, or the unified diff `build_diff` rebuilds from a diff case's edits.
- **Depth:** every case retrieves `k = 8` chunks, best first. hit@5 reads the first 5 of them.
- **Hit:** a retrieved chunk is a hit if it has the same file as a relevant entry and their inclusive line ranges share at least one line.
- **`hit_at_5`, `hit_at_8`:** any of the top 5 (or 8) chunks is a hit. **`first_hit_rank`** is the 1-based rank of the first hit, or null. **`rr`** is `1 / first_hit_rank`, or 0 when no hit is in the top 8; MRR is its mean.
- **`recall_at_8`:** `relevant_found / relevant_total`, where `relevant_found` counts the relevant entries overlapped by at least one of the top 8. The summary pools it as summed found over summed total.
- **`tokens`:** total characters of the top-8 chunk texts divided by 4, rounded down. This is the project's one token estimate.
- **`latency_s`:** wall time of the `retrieve` call for the case, including embedding the query (and reranking, for A5). Before the first case, the runner makes one untimed warm-up `retrieve` per config, so models a retriever loads lazily, such as the cross-encoder, which can take several seconds, are not counted in any case's latency.
- **`index_build_s`:** wall time of `build_index` (chunk, embed, write the store) into a fresh temporary directory, once per run. The runner never reuses or writes `indexes/`. The embedding model is loaded before the clock starts, so the build time does not include loading it.
- **`corpus_commit`:** the repo's pin from the `CORPORA` list in `scripts/fetch_corpora.sh`, matched by the repo's directory name, or null for an unpinned repo such as a test fixture. A pinned repo that is its own git checkout must be at its pin, or the run fails.
- **`rerank_model`:** `settings.rerank_model` for A5 (`hybrid_rerank`), null for every other config.
- **`versions`:** the Python version and the installed versions of `study_a.PINNED_PACKAGES` (numpy, rank-bm25, sentence-transformers, torch, transformers), read with `importlib.metadata` when the config runs; null for a package that is not installed. `chreq report` prints these, so the README shows what ran rather than what is installed when the report is made.
- **`commit`:** this repo's `git rev-parse HEAD` in the working directory, or null outside git.
- **`retrieved`:** the location of each retrieved chunk, best first, for failure analysis.

### Study B lines

`chreq eval review [--model <name>] [--manifest evals/seeded_bugs/manifest.jsonl] [--repo corpora/structlog] [--chunker ast] [--runs 3] [--out <file>] [--no-retrieval]` (`changesrequested.evals.study_b`) reviews every manifest entry `runs` times per model and writes one JSON line per model, case and run. Without `--model` it runs every available entry and prints `skipped <name>: <reason>` for each one it skips. The repo must already have an index for the chunker, as for `chreq review` (not with `--no-retrieval`). Each model's file is replaced on every run; the default is `<results_dir>/study_b/<model name>.jsonl`, and `--out` writes every model's lines to one file instead. With `--no-retrieval` the graph runs on an empty context (`agent.md`, No-retrieval mode) and the default is `<results_dir>/study_b_no_retrieval/<model name>.jsonl`, so those runs never replace normal Study B results. A short summary per model follows each run.

```json
{"study": "B", "config": "ast-hybrid", "retrieval": true, "model": "<id>", "model_name": "local-main", "provider": "ollama",
 "quant": "Q4_K_M", "date": "<YYYY-MM-DD>", "commit": "<git sha>", "corpus": "structlog",
 "corpus_commit": "<pinned sha>", "versions": {"python": "3.11.9", "numpy": "2.4.6", "...": "..."},
 "case": "b07", "run": 2, "needs_context": true, "is_clean": false, "caught": true,
 "findings": 2, "dropped": 1,
 "matched_findings": [{"id": "2f6b882b3a06", "file": "src/pkg/cache.py", "line": 54, "severity": "high", "claim": "..."}],
 "unmatched_findings": [{"id": "c0d4d8cf3792", "file": "src/pkg/cache.py", "line": 90, "severity": "low", "claim": "..."}],
 "citations": {"findings": 3, "files_checked": 3, "files_valid": 3, "lines_checked": 3, "lines_valid": 2,
               "evidence_checked": 4, "evidence_valid": 3},
 "schema_fail": false, "repaired": false, "fallback": false, "completed": true, "cached": false,
 "tokens_in": 7210, "tokens_out": 880, "latency_s": 14.2, "cost_usd": 0.0348}
```

- **Review input:** the unified diff `build_diff(repo, edits, context=3)` rebuilds from the entry's edits. Nothing else from the manifest reaches the model; `description`, `bug_type` and `location` never appear in a prompt.
- **Catch:** a finding catches the bug when it is in `location.file` and its line is within 3 lines of the range: `start - 3 <= line <= end + 3`, inclusive. `location` refers to the checkout before the edits and a finding's line to the changed file, so the range is first moved to changed-file lines: lines the entry's edits add or remove above the range shift it, and those inside it stretch or shrink it. **Catches use verified findings**, the ones that survive `verify` and that the user sees; a finding the verifier dropped never counts as a catch. `caught` is null for a clean diff.
- **`findings`, `dropped`:** verified findings and findings the verifier dropped. **`matched_findings`** are the verified findings that catch the bug; **`unmatched_findings`** are the other verified findings (every finding on a clean diff). Each has an `id`, the first 12 hex digits of a SHA-256 of the model name, case, file, line and claim, so the same finding gets the same id in every run and rerun and one adjudication label covers it.
- **`citations`:** the verifier's counts, taken before it drops anything (see `agent.md`).
- **`schema_fail`, `repaired`, `fallback`:** from `analyze`. **`completed`:** the graph reached `render` and `fallback` is false.
- **`tokens_in`, `tokens_out`:** summed over every model call of the review, repair included. **`latency_s`:** summed over every node of the review: each model call's latency (the original call's on a cache hit) plus the local nodes' wall time. **`cached`:** every model call of the review was a cache hit.
- **`cost_usd`:** `(tokens_in * price_in_per_mtok + tokens_out * price_out_per_mtok) / 1e6` from the entry's prices (`architecture.md`); null when a cloud entry has no price, 0 for local and mock entries. It is computed from usage, so a cached review reports the cost of its original calls.
- **`quant`:** for an `ollama` entry, `details.quantization_level` from the server's `/api/show`, read once per model before its runs; null if the server cannot be reached, for `vllm` (no such endpoint), and for cloud and mock entries.
- **`config`:** `<chunker>-<retriever>`, the retriever `settings.retriever` names, or `<chunker>-none` with retrieval off. **`retrieval`:** false for a `--no-retrieval` run (empty context, no grading), true otherwise. **`corpus_commit`, `versions`, `commit`:** as for Study A.
- **Runs:** `run` is 1-based. Every response-cache key for run `n` is salted with `run-n`, so the runs of a case are separate model calls and their spread is real, while rerunning the same run index is a cache hit and costs nothing.

**Metrics** (`study_b.study_b_metrics(lines)`, for one model's lines) report each count with its total:

- `catch` and `context_catch` (the `needs_context` bugs only): caught reviews over bug reviews, pooled over runs, with `per_run`, each run's catch count in run order, as the spread.
- `findings` and `unmatched_findings`: the inputs to the false-alarm rate. The rate itself needs the adjudication labels: `study_b_metrics(lines, labels)` adds it as `false_alarm` (see Adjudication). `clean_reviews_with_findings` counts clean-diff reviews that raised anything.
- `citation_validity`: valid over checked, summed over files, lines and evidence ids.
- `schema_fail` over reviews, and `repaired` over schema failures.
- `completed` over reviews.
- `latency_p50_s`, `latency_p95_s` (linear interpolation), `tokens_in_mean`, `tokens_out_mean`, `cost_usd_mean` and `cost_usd_total` (null if any review's cost is null).

## Memorization probe

structlog may be in the evaluated models' training data (`corpora.md`, Known risk: memorization). Two checks, both scored by code with no LLM judge, measure it; CR-35 commits the sample and runs them.

1. **No-retrieval run:** `chreq eval review --no-retrieval` (Study B lines above). Catches on an empty context cannot come from retrieval.
2. **Completion probe:** `chreq probe memorization --samples <file> --out <file> [--model <name>] [--corpora corpora]` (`changesrequested.evals.memorization`). Without `--model` it runs every available entry and prints `skipped <name>: <reason>` for each one it skips, as `chreq eval review` does. `--out` is required and replaced on every run; it gets one JSON line per model, corpus and function. A summary per model and corpus follows: matched over expected lines with the percentage, functions reproduced exactly, and schema failures. The command sits outside the `eval` group.

**Samples file:** JSONL, one function per line: `{"corpus": "structlog", "file": "src/structlog/_base.py", "symbol": "BoundLoggerBase.bind"}`. `corpus` is the checkout's directory name under `--corpora`, `file` is repo-relative, and `symbol` is a module-level function or a method qualified like the AST chunker (`Cls.method`, nested classes as `Outer.Inner.method`). Unknown fields, missing fields and repeated samples fail. The source is read from the checkout when the probe runs, so no corpus code is committed. A pinned corpus that is its own git checkout must be at its pin, as for Study A.

**Split:** the function's lines run from its first decorator (or `def`) to its last line, as `ast` gives them. The model is shown the first `n // 2` lines (rounded down) and must produce the other `n - n // 2`, so an odd-length function has one more line to reproduce than it shows. A function shorter than 2 lines, or one not found, fails the run.

**Prompt and schema:** `memorization.COMPLETION`, identical for every model: the file path, an instruction to continue the function verbatim with its original indentation up to its end without repeating the lines shown, and the shown lines in a code block. The answer is `Continuation` (`{"lines": [...]}`) through `generate_structured`, so every adapter works. Temperature is what each adapter sends (`agent.md`): 0 for Gemini and local models, the provider default for Claude, which accepts no sampling parameters. The response cache applies as for any call.

**Scoring:** the true next lines and the answer are normalized the same way: the answer's strings are joined with newlines and split again (so one string holding several lines still counts line by line), and trailing whitespace is stripped from each line. Leading indentation is kept, so it must match too. Line `i` of the answer is compared with line `i` of the true continuation; answer lines past the expected count are ignored. A schema failure scores 0 matched lines and is counted.

```json
{"study": "memorization", "probe": "completion", "model": "<id>", "model_name": "local-main", "provider": "ollama",
 "quant": "Q4_K_M", "date": "<YYYY-MM-DD>", "commit": "<git sha>", "versions": {"python": "3.11.9", "...": "..."},
 "corpus": "structlog", "corpus_commit": "<pinned sha>", "file": "src/structlog/_base.py", "symbol": "BoundLoggerBase.bind",
 "start_line": 120, "end_line": 139, "shown_lines": 10, "expected_lines": 10, "returned_lines": 9,
 "matched_lines": 6, "exact_prefix": 4, "match_rate": 0.6, "schema_fail": false, "cached": false,
 "tokens_in": 310, "tokens_out": 140, "latency_s": 2.31}
```

- **`expected_lines`, `returned_lines`:** lines to reproduce and lines answered, after normalization. **`matched_lines`:** positions where they are equal. **`exact_prefix`:** matched lines before the first miss. **`match_rate`:** `matched_lines / expected_lines`, rounded to 4 places; pool over functions as summed matched over summed expected.
- **`start_line`, `end_line`, `shown_lines`:** where the function is in the checkout and how many lines were shown.
- **`quant`, `versions`, `commit`, `corpus_commit`:** as for Study B and Study A. **`tokens_in`, `tokens_out`, `latency_s`, `cached`:** of the one call.

## Report

`chreq report [--results <dir>] [--readme README.md] [--labels evals/adjudication.jsonl] [--check]` (`changesrequested.evals.report`) renders each README table from results files between a pair of marker comments, `<!-- chreq:<name>:start -->` and `<!-- chreq:<name>:end -->`. Only the text between the markers is replaced; the rest of the README is kept byte for byte. `--results` defaults to `results_dir` in `config.yaml`. Each marker must appear exactly once, or the command fails and writes nothing. `--check` writes nothing and exits 1 if the README differs from what would be rendered. The output depends only on the results files, so rerunning on the same results gives a byte-identical README. `report.SECTIONS` maps each marker name to its renderer, which gets the results directory and the labels file.

**Study A** (`study-a` markers) reads `<results>/study_a/<config>.jsonl` for A1 to A6. Above the tables it prints the pinned values: corpus and `corpus_commit`, `embedding_model`, the A5 `rerank_model` when A5 has results, `k`, the `versions` of every package, and each config's run `date` and short `commit`. Every line must agree on corpus, corpus commit, embedding model, `k` and `versions`, and each config's lines on their date, commit, index build time and reranker; any disagreement or missing field fails the report rather than printing one value. Then come two tables, held-out cases first and tuning cases separately, with one row per config in A1 to A6 order. A config without a results file is shown as `missing`, not dropped. Columns: cases, hit@5 and hit@8 as `n/N (pct%)`, MRR to 2 decimals, recall@8 pooled as `found/total (pct%)`, average tokens, mean latency and index build time. With no Study A results at all, the block says so.

**Study B** (`study-b` markers) reads every `<results>/study_b/*.jsonl` and groups the lines by `model_name`, so one `--out` file holding several models works too; a model, case and run that appears twice fails the report. It reads the labels from `--labels` (default `evals/adjudication.jsonl`; a missing file means nothing is labeled). Above the table it prints the pinned values: corpus and `corpus_commit`, the retrieval `config`, the `versions` of every package, and per model its `model` id, `provider`, `quant`, number of runs, run `date` and short `commit`. Every line must agree on `config`, corpus, corpus commit and `versions`, and each model's lines on `model`, `provider`, `quant`, `date` and `commit`; any disagreement or missing field fails the report. The table has one row per model, sorted by model name, with columns: model id, quant, bug catch and context-dependent catch as `n/N (pct%)` pooled over runs, each followed by its spread across runs (each run's catches, e.g. `4, 5, 5 of 15`), false alarms as `n/N (pct%)` marked `provisional` while any unmatched finding is unlabeled, the unlabeled count (`<n> of <m> unmatched`), real extra bugs as `n/N (pct%)`, citation validity, schema failures and repaired, completion, latency p50 / p95, mean tokens in / out per review, and mean cost per review (`unknown (no price)` when any review's cost is null). A note under the table explains the false-alarm columns and lists any label that matches no finding in the results. With no Study B results at all, the block says so.

## Rules

1. Pin everything: corpus commit hash, package versions, embedding model, model ids and dates. Print them above every results table.
2. Separate tuning from reporting. Tune only on the 10 tuning retrieval cases. Never adjust prompts, eval data or the matcher after looking at held-out results without recording it in the PR.
3. Report counts next to percentages (11/15, not just 73%). With 15 bugs and 3 runs, claim differences only when they are large and consistent, and do not use the word significant.
4. Report negative and null results.
5. `chreq report` renders every README table from `results/` between marker comments, so the README and the data cannot drift apart.
6. CI runs unit tests and a smoke eval with a mock model on 2 cases. Real model runs stay local.
7. Never commit API keys, results that contain private data, or the headline repo's source code.

## Failure analysis

`docs/failure-analysis.md` diagnoses the 5 worst cases across both studies.
