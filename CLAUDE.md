# changesrequested

changesrequested (CLI: `chreq`) reviews a code diff using retrieval over the surrounding repo. The project answers one question with numbers: does code-aware (AST) chunking make AI code review measurably better than naive chunking, and how do Claude, Gemini and a local ~30B model compare when everything else is held fixed?

The tickets are GitHub issues titled `CR-NN: ...`, grouped into milestones M1 to M5.

## Read first

Each ticket links the spec section it implements. Read that before writing code.

| File | Covers |
| --- | --- |
| `docs/spec/architecture.md` | Scope, out-of-scope list, repo layout, stack, `config.yaml` |
| `docs/spec/data.md` | Corpora, retrieval cases, seeded bugs |
| `docs/spec/retrieval.md` | Chunkers, retrievers, Study A |
| `docs/spec/agent.md` | Model adapters, LangGraph nodes, verifier |
| `docs/spec/evals.md` | Study B, metrics, results format, eval rules |
| `docs/spec/launch.md` | README order, repo settings, profile |

## Commands

These are filled in as the tickets land. Update this section in the same PR that introduces a command.

- Install: `pip install -e .`
- Test: `pytest`
- Real-call smoke tests (cost money): `pytest -m manual`
- Mock-model end-to-end smoke test (no keys, no network): `pytest -m smoke`
- Lint: `ruff check .`
- Check config: `chreq config check`
- Fetch corpora: `./scripts/fetch_corpora.sh`
- Render README tables from `results/`: `chreq report` (`--check` exits 1 if the README is out of date; `--labels` overrides `evals/adjudication.jsonl`)
- List Study B findings still to adjudicate: `chreq eval unlabeled` (reads `results/study_b/` and `evals/adjudication.jsonl`; `--results`, `--labels` override them)
- Score a Study A retrieval config: `chreq eval retrieval --config A1` (writes `results/study_a/A1.jsonl`; `--cases`, `--repo`, `--out` override the defaults)
- Run Study B: `chreq eval review --model <name> --runs 3` (needs `chreq index <repo> --chunker ast` first; without `--model` it runs every available entry and writes `results/study_b/<model name>.jsonl` each; `--manifest`, `--repo`, `--chunker`, `--out` override the defaults; `--no-retrieval` reviews on an empty context, needs no index and writes `results/study_b_no_retrieval/<model name>.jsonl`)
- Memorization completion probe: `chreq probe memorization --samples <file> --out <file>` (one line per model, corpus and function; `--model`, `--corpora` override the defaults)
- Review a diff: `chreq review --diff <file> --repo <path> --model <name>` (needs `chreq index <path> --chunker ast` first; `--format json` for JSON; `--no-retrieval` for an empty context)
- Index a repo: `chreq index corpora/auxcord-mcp --chunker naive` (writes `indexes/auxcord-mcp/naive/`)
- Validate eval data: `chreq data validate --repo <checkout> --cases evals/retrieval_cases.jsonl` (or `--bugs evals/seeded_bugs/manifest.jsonl`)

## Conventions

- Typed Python 3.11+. Small functions. Choose clarity over cleverness.
- Do not add a dependency or a feature unless a ticket asks for it. Anything outside the ticket's acceptance criteria and the spec's scope table stays out.
- Settings and model choice come from `config.yaml`. Never hard-code a model id in code.
- API keys come from environment variables only, optionally loaded from the gitignored `.env`. Never write a key to any other file, a log or a results line.
- Tests do not call real model APIs. Real-call smoke tests are marked manual.

## Eval rules

- Never change eval data, prompts or the matcher after looking at held-out results without recording the change in the PR description.
- Do not use an LLM as the judge for headline metrics.
- Report counts next to percentages, and report negative results.
- Every number in the README must come from `results/` through `chreq report`.

## Workflow per ticket

1. Read the ticket and the spec section it links. If they conflict, stop and ask.
2. Create a branch named `cr-NN-short-name`.
3. Implement only what the ticket lists, with tests.
4. Run every acceptance command and tick the boxes in the PR description.
5. Open a PR that says `Closes #<issue>`. Update the spec in the same PR if a contract changed.

Work one ticket per session.
