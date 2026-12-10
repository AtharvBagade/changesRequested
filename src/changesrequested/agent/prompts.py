"""Prompts for the model-calling nodes. Identical for every model.

A per-model change is recorded as a finding, never applied here silently
(docs/spec/agent.md).
"""

from changesrequested.agent.state import ContextChunk

ANALYZE = """\
You are reviewing a change to a Python repository. Find defects the change \
introduces: wrong results, crashes, broken contracts with the code it calls or \
that calls it, unhandled cases. Do not report style, naming or formatting. If \
the change is correct, return no findings.

For each finding give:
- file: the repo-relative path of the changed file the problem is in.
- line: the line in the changed (new) version of that file.
- severity: "high" (wrong results or a crash in normal use), "medium" (wrong \
in edge cases) or "low" (minor).
- claim: what is wrong and why, in one or two sentences.
- evidence_chunk_ids: the ids of the context chunks below that support the \
claim. Use only ids listed below; leave the list empty if the diff alone shows \
the problem.
- suggested_test: a test that fails on this change and passes once it is fixed.

Answer with JSON only: {{"findings": [{{"file": ..., "line": ..., \
"severity": ..., "claim": ..., "evidence_chunk_ids": [...], \
"suggested_test": ...}}]}}

## Diff

```diff
{diff}
```

## Context

Code retrieved from the repository as it was before the change. Each chunk is \
labeled with its id, file and line range.

{chunks}
"""

# The one repair attempt: the original request, then the invalid answer and
# the validation error, asking for corrected output.
REPAIR = """\
{request}

## Your previous answer

Your previous answer to the request above failed validation. It was:

```text
{raw_text}
```

The validation error was:

```text
{error}
```

Answer the request again with corrected JSON only, in the format given above.
"""

GRADE_CONTEXT = """\
You are preparing to review a change to a Python repository. Below are the \
diff and the code retrieved from the repository so far. Do not review the \
change yet. Decide whether the context is enough to judge whether the change \
is correct: the definitions the changed code calls, the code that calls it, \
and the tests that cover it.

Give:
- sufficient: true if the context is enough, false if something needed is \
missing.
- missing: what is missing, one item per entry, each naming a specific \
function, class, constant or test and why it is needed. Leave it empty when \
sufficient is true.

Answer with JSON only: {{"sufficient": ..., "missing": [...]}}

## Diff

```diff
{diff}
```

## Context

Code retrieved from the repository as it was before the change. Each chunk is \
labeled with its id, file and line range.

{chunks}
"""

REWRITE_QUERY = """\
You are searching a Python repository for code needed to review a change. \
The code retrieved so far lacks the information listed below. Write one \
search query per item. A query is matched against code chunks (functions, \
classes, tests), so use the names, signatures and words that would appear in \
that code.

Answer with JSON only: {{"queries": [...]}}

## Diff

```diff
{diff}
```

## Missing information

{missing}
"""

NO_CONTEXT = "(no chunks were retrieved)"


def analyze_prompt(diff: str, chunks: list[ContextChunk]) -> str:
    return ANALYZE.format(diff=diff.rstrip("\n"), chunks=_chunks(chunks))


def grade_context_prompt(diff: str, chunks: list[ContextChunk]) -> str:
    return GRADE_CONTEXT.format(diff=diff.rstrip("\n"), chunks=_chunks(chunks))


def rewrite_query_prompt(diff: str, missing: list[str]) -> str:
    items = "\n".join(f"- {item}" for item in missing)
    return REWRITE_QUERY.format(diff=diff.rstrip("\n"), missing=items)


def _chunks(chunks: list[ContextChunk]) -> str:
    return "\n\n".join(_chunk(chunk) for chunk in chunks) or NO_CONTEXT


def repair_prompt(request: str, raw_text: str, error: str) -> str:
    return REPAIR.format(
        request=request.rstrip("\n"), raw_text=raw_text.rstrip(), error=error.rstrip()
    )


def _chunk(chunk: ContextChunk) -> str:
    symbol = f" ({chunk.symbol})" if chunk.symbol else ""
    return (
        f"### chunk {chunk.chunk_id}: {chunk.file} lines "
        f"{chunk.start_line}-{chunk.end_line}{symbol}\n\n"
        f"```python\n{chunk.text.rstrip()}\n```"
    )
