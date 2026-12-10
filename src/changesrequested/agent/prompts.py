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

NO_CONTEXT = "(no chunks were retrieved)"


def analyze_prompt(diff: str, chunks: list[ContextChunk]) -> str:
    rendered = "\n\n".join(_chunk(chunk) for chunk in chunks) or NO_CONTEXT
    return ANALYZE.format(diff=diff.rstrip("\n"), chunks=rendered)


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
