# Review agent and model layer

The agent is a LangGraph graph with one retry loop and a deterministic verifier. Only grading, query rewriting and analysis call a model, so most of the graph is testable without one.

## Model adapters

Every model call goes through one protocol:

```text
ModelAdapter.generate_structured(prompt, schema) -> validated object + usage + latency
```

- Adapters: Claude (Anthropic SDK), Gemini (Google GenAI SDK), local (OpenAI-compatible endpoint).
- Which adapter and model id to use comes from `config.yaml`. See `architecture.md`.
- Responses are cached on disk, keyed by a hash of the prompt and model entry, so reruns are free.
- Schema failures are reported in the result, never raised, so they can be counted.
- Prompts and the graph are identical across models. A per-model prompt tweak is recorded as a finding, never applied silently.

### Contract (`src/changesrequested/models/`)

- `base.py`: `ModelAdapter` protocol with `entry` (the config entry) and `generate_structured(prompt: str, schema: type[T]) -> StructuredResult[T]`, where `T` is a Pydantic model. `StructuredResult` has `output` (`T` or `None`), `usage` (`tokens_in`, `tokens_out`), `latency_s`, `model` (the entry's model id), `failure` and `cached`. `failure` is a `SchemaFailure` with `raw_text` and `error`, set whenever `output` is `None`: invalid JSON, a validation error, or an unfinished call (`stop_reason` refusal or max tokens). API and network errors still raise.
- A provider adapter subclasses `BaseAdapter` and implements only `_complete(prompt, schema) -> RawCompletion` (text, usage, latency, optional error). `BaseAdapter` does caching and validation, so they behave the same for every provider.
- `factory.py`: `make_adapter(entry, *, cache_dir=DEFAULT_CACHE_DIR, cache_salt=None)` returns the adapter for the entry's `provider`. Adapters register by import path in `ADAPTERS`. `cache_dir=None` turns caching off; `cache_salt` goes into every cache key.
- `cache.py`: one JSON file per call at `.chreq-cache/responses/<key>.json` (gitignored, relative to the working directory). The key is a SHA-256 of the prompt, the schema's JSON schema, the model entry without its prices, and the cache's `salt` when it has one (no salt leaves the key unchanged). The raw completion is cached, not the parsed object, and it is validated again on every hit. A hit makes no API call and reports the original call's usage and latency with `cached=True`.
- Temperature: 0 where the provider accepts it. The Claude adapter sends none, because current Anthropic API versions reject sampling parameters, so the provider default is the lowest setting available. Claude runs with its default thinking and effort; thinking tokens count in `tokens_out`.
- `local.py`: `LocalAdapter` serves both `ollama` and `vllm` through the OpenAI-compatible chat completions API at the entry's `endpoint`, with a placeholder key (local servers need none). It sends `temperature=0`, `max_tokens=16000` (the same limit as Claude and Gemini) and `response_format` of type `json_schema` built from the Pydantic schema. `prompt_tokens` and `completion_tokens` map to `tokens_in` and `tokens_out`; `finish_reason` `length` or `content_filter` sets `error`. The context window is a server setting, not a request field: Ollama's OpenAI-compatible API ignores `num_ctx` (see `docs/local-model.md`).
- Gemini (`gemini.py`): the key is read from `GEMINI_API_KEY` only and passed to the client explicitly, so `GOOGLE_API_KEY` or Vertex settings in the environment are ignored. Requests send `temperature=0`, `max_output_tokens=16000` (the same limit as Claude) and JSON response mode with the Pydantic model's JSON schema (`response_json_schema`); validation still happens in `BaseAdapter`. Gemini runs with its default thinking. `tokens_out` is answer tokens plus thinking tokens (`candidates_token_count + thoughts_token_count`), which matches Claude, and thinking also counts against the output limit for both. `tokens_in` is `prompt_token_count`. Any finish reason other than `STOP` (for example `MAX_TOKENS`, `SAFETY`, `RECITATION`) and a blocked prompt (`block_reason`) set the failure's `error`, which plays the same role as Claude's refusal and max-tokens stop reasons. Safety blocks therefore count as failures, not as missed findings. Google advises against low temperatures for Gemini 3 models (it says they can cause looping). If the chosen model shows this, record it as a finding before changing the setting.
- Mock (`mock.py`, tests and CI only): `MockAdapter` makes no network call. Its `_complete` returns canned text from the entry's `responses` file, keyed by the schema class name, so the text goes through the same validation as a real model's. Each schema has a list of rules; the first rule whose optional `if_prompt_contains` is in the prompt answers, returning its responses in order and repeating the last. A JSON object is sent as JSON text and a string verbatim, so a test can force a schema failure. Usage is derived from text length (4 characters per token) and latency is a fixed 0.001 s. A missing schema or no matching rule raises `MockResponseError`, since it is a test setup error. Caching works as for any adapter; a cache hit does not advance a rule's sequence.
- Repeats: identical calls hit the cache, so the Study B runner salts the cache with the run index (`run-1`, `run-2`, ...). The 3 runs per case are separate calls, and rerunning the same run index is still a hit (see `evals.md`, Study B lines).

## State

A Pydantic model passed between nodes: `diff`, `index_id`, `queries`, `chunks`, `attempts`, `sufficient`, `missing`, `findings`, `dropped_findings`, `errors`, and `usage` (tokens in and out, latency per node).

### Contract (`src/changesrequested/agent/`)

- `state.py`: `ReviewState` holds `diff`, `index_id` (`<repo name>/<chunker>`), `files` (list of `FileChange`, the output of `parse_diff`), `queries` (`Query`: `text`, `source`), `chunks` (`ContextChunk`: `chunk_id`, `file`, `symbol`, `start_line`, `end_line`, `text`, `reason` of `query` or `linked_test`, `tokens`), `attempts` (retrieval rounds), `sufficient` (the last grade; `None` until graded or when grading failed), `missing` (the last grade's list of missing information), `findings`, `dropped_findings` (`DroppedFinding`: `finding`, `reasons`), `citations` (`CitationCounts`, see `verify`), `schema_fail`, `repaired`, `fallback` (see `analyze`), `errors` (strings, prefixed with the node name), `usage` (one `NodeUsage` per node run: `node`, `tokens_in`, `tokens_out`, `latency_s`, `cached`) and `report` (set by `render`). Nodes return only the fields they change, and every field is overwritten, not merged, so a node that adds to a list returns the whole list.
- A `FileChange` has `path`, `status` (`modified`, `added` or `deleted`), `hunks`, `parsed` and `symbols`. A `Hunk` has its header numbers, its body lines with prefixes, `added` (new-file line numbers of `+` lines) and `deleted_at` (for each pure deletion, the new-file line just before it, at least 1). A `ChangedSymbol` has `file`, `name` (qualified like the AST chunker), `kind` (`function` or `class`), `start_line` (decorators included), `end_line`, `signature` and `docstring`.
- `schemas.py`: the model's structured output. `Analysis` is `{findings: list[Finding]}`. `Finding` is `file`, `line` (in the new version of the file), `severity` (`low`, `medium` or `high`), `claim`, `evidence_chunk_ids` (index chunk ids, the same ids the prompt shows) and `suggested_test`. `ContextGrade` is `{sufficient: bool, missing: list[str]}` (`grade_context`). `RewrittenQueries` is `{queries: list[str]}` (`rewrite_query`). The mock keys canned answers by these class names.
- `graph.py`: `build_graph(ctx)` wires `parse_diff -> build_queries -> retrieve -> grade_context`, a conditional edge from `grade_context` (`after_grade`) to `analyze` or `rewrite_query`, `rewrite_query -> retrieve`, `analyze -> verify` and `verify -> render`, one `add_edge` per arrow. Things that are not state (repo path, loaded index, retriever, adapter, report format) live in a `ReviewContext` bound to each node when the graph is built. `load_context` finds the index with `index_dir(repo name, chunker)` and raises `IndexNotFoundError` if it is missing; it never builds one. `run_review(ctx, diff, index_id)` returns the final state.
- `parse_diff` reads git and plain `diff -u` output. It rebuilds each changed file's new version by applying the hunks in memory to the file in the checkout, then parses it with `ast`. Each changed line (added lines and deletion anchors) is credited to the innermost function, method or class whose span contains it, so editing a method marks the method and not its class. A file whose hunks do not match the checkout or whose new version does not parse keeps its hunks, with `parsed = false` and no symbols.
- `build_queries`: one query per changed symbol, its qualified name, signature and docstring on separate lines. A hunk that no changed symbol covers queries its changed lines instead. Identical queries are kept once.
- `retrieve` asks `make_retriever(settings.retriever, ...)` for the top 8 per query (the hit@8 cut). Candidates come in this order: each query's top hit, then the tests linked to changed symbols (`linked_tests`), then the remaining hits round-robin by rank. Duplicates are dropped and chunks already in the state are kept first. A chunk that would go over `context_token_budget` is skipped, and a smaller one later in the list may still fit.
- Token estimate: the stack has no tokenizer, so context size is `ceil(len(text) / 4)` per chunk. It is used only for the budget. Reported model usage comes from the provider.
- `grade_context` makes one `generate_structured` call with `ContextGrade` after every `retrieve`, including the last one allowed, so the final state records whether the review ran on sufficient context. The prompt (`prompts.py`) shows the diff and the chunks labeled as in `analyze`'s prompt, and asks for sufficiency and a list of missing items. A schema failure adds `grade_context: schema failure: <error>` to `errors`, sets `sufficient` to `None` and `missing` to empty, and the review goes on to `analyze` with the context it has.
- `rewrite_query` makes one `generate_structured` call with `RewrittenQueries`; the prompt shows the diff and the missing list. New queries are appended to the old ones with source `rewrite_query:<attempts>`, and a text already queried or blank is dropped. Old queries are kept so the report lists every query run; rerunning them adds nothing, because retrieval is deterministic and their hits are already in the context or did not fit the budget. A schema failure adds `rewrite_query: schema failure: <error>`, adds no queries, and the loop still goes back to `retrieve` (bounded by the cap).
- `analyze` makes one `generate_structured` call with `Analysis`. The prompt (`prompts.py`, the same for every model) shows the diff and each chunk under a heading giving its id, file, line range and symbol. A schema failure adds `analyze: schema failure: <error>` to `errors`, sets `schema_fail`, and makes exactly one repair call (`repair_prompt`): the original request, then the invalid output and the validation error, asking for corrected JSON only in the format given above. Its usage is a separate `analyze_repair` entry. If the repair validates, its findings are used and `repaired` is set. If not, `analyze: repair failed: <error>` is added, findings are empty and `fallback` is set. So `schema_fail` counts first-try failures, `repaired` counts the ones the repair saved, and `fallback` marks runs that do not count toward graph completion (`evals.md`).
- `verify` (`verify.py`, no model) checks each finding's citations against the diff and the retrieved chunks, using exact path matches:
  - file: a file in the diff (`FileChange.path`) or the file of a retrieved chunk. Otherwise `bad_file`.
  - line: inside a hunk's new-file range for that file (`new_start` to `new_start + new_count - 1`, plus its `deleted_at` anchors) or inside a retrieved chunk's `start_line`-`end_line` for that file. Otherwise `bad_line` (a bad file always has a bad line too).
  - evidence: every id in `evidence_chunk_ids` is a retrieved chunk's id. Otherwise `bad_evidence`. An empty list is valid, because the prompt allows it when the diff alone shows the problem.
  A finding failing any check moves to `dropped_findings` as a `DroppedFinding` with every reason it failed, and is logged as a warning. Before dropping, `citations` (`CitationCounts`) records `findings` and, for files, lines and evidence ids, how many were checked and how many were valid (`files_checked`, `files_valid`, `lines_checked`, `lines_valid`, `evidence_checked`, `evidence_valid`; one file and one line per finding, every listed evidence id). Citation validity in `evals.md` is computed from these.
- `render` writes Markdown by default, or JSON with `--format json` (findings, dropped findings with reasons, citation counts, `schema_fail`, `repaired`, `fallback`, errors, queries, context chunk metadata without text, attempts, usage). The Markdown report has a `Receipts` section after the findings: the citation counts, each dropped finding with its reasons, and a line when the output was repaired or fell back. `render` cannot time itself, so the report's usage table ends at `verify`.
- CLI: `chreq review --diff <file> --repo <checkout> --model <name> [--chunker ast] [--format markdown|json] [--trace <path>]` prints the report to stdout (`--trace`: see Traces). The diff must apply to the checkout the index was built from.

## Nodes

| # | Node | Uses a model? | What it does |
| --- | --- | --- | --- |
| 1 | `parse_diff` | No | Extract files, hunks and changed symbols with `ast` |
| 2 | `build_queries` | No | One query per changed symbol: name, signature and docstring |
| 3 | `retrieve` | No | Hybrid retrieval per query, deduplicate, cap at a 6,000-token context budget, add linked tests |
| 4 | `grade_context` | Yes | Structured output: is the context enough, and what is missing? |
| 5 | `rewrite_query` | Yes | Turn the missing-information list into new queries, then back to `retrieve` |
| 6 | `analyze` | Yes | Produce findings with file, line, severity, claim, evidence chunk ids and a suggested test |
| 7 | `verify` | No | Drop any finding whose file, line or evidence id is not in the diff or retrieved chunks, and log what was dropped |
| 8 | `render` | No | Markdown or JSON report |

## Edges and failure handling

- `grade_context` goes to `analyze` when the context is sufficient, grading failed (`sufficient` is `None`), or `attempts` has reached `settings.max_attempts` (2 in `config.yaml`). Otherwise it goes to `rewrite_query`, which loops back to `retrieve`. With the cap at 2 a review makes at most 2 grading calls and 1 rewrite call.
- If `analyze` returns output that fails schema validation, run one repair attempt that shows the validation error. If that also fails, return an empty result with a flag set. Count both events.
- The verifier is deterministic. It turns "does the model hallucinate citations" into a number without a second model to trust. The README may call this node `receipts`.

## Traces

Write a JSONL trace per run: node, input hash, output, tokens, latency. A Langfuse or LangSmith screenshot of one run is optional for the README.

### Contract (`src/changesrequested/agent/trace.py`)

- `Tracer(path, run_id)` truncates `path` (creating its directory) and appends one JSON line per usage entry a node adds, in run order. `ReviewContext.tracer` defaults to `None`; then `build_graph` binds the nodes unwrapped and no file is written. With a tracer, `build_graph` wraps each bound node with `traced(name, node, tracer)`, so nodes do not know about tracing.
- One line per node run: a node that runs twice in the retry loop writes two lines. `analyze` writes a second line, `analyze_repair`, when it makes the repair call. So the lines' `node` values equal `[u.node for u in state.usage]`.
- Line fields: `run_id`, `step` (0-based line index in the run), `node`, `input_hash`, `output`, `tokens_in`, `tokens_out`, `latency_s`, `cached`. The last four are copied from the line's `NodeUsage`. There is no timestamp.
- `input_hash`: SHA-256 hex of the canonical JSON (sorted keys, no spaces) of the node's whole input state except `usage`, whose latencies differ between identical runs. Identical runs give identical hashes. The `analyze_repair` line repeats `analyze`'s hash.
- `output`: the node's state update without `usage`, as JSON data. Any string longer than 300 characters (`MAX_STRING_CHARS`: chunk texts, the report) is cut to its first 300 characters followed by `...[N chars]`, where N is the full length. The `analyze_repair` line has `output: null`; the node's result is on the `analyze` line.
- Traces hold state only: no prompts, settings, environment variables or API keys.
- CLI: `chreq review ... --trace <path>` writes the trace with a random 12-hex-character `run_id`. Off by default. The Study B runner should write one file per case and run under its results directory (for example `results/study_b/traces/<model>/<case>-<run>.jsonl`) and pass its own `run_id`.

```json
{"run_id": "r1", "step": 3, "node": "grade_context", "input_hash": "71d40e5b…", "output": {"sufficient": false, "missing": ["the signature of ledger.fees.late_fee_cents"]}, "tokens_in": 971, "tokens_out": 20, "latency_s": 0.001, "cached": false}
```
