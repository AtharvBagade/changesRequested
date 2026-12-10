"""The review graph's nodes. Each takes the state and returns the fields it changes.

Things a node needs that are not state (the repo checkout, the loaded index,
the retriever, the model adapter) live in a `ReviewContext` bound when the
graph is built, so the state stays plain, serializable data.
"""

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from changesrequested.agent import diff as diff_parser
from changesrequested.agent.prompts import (
    analyze_prompt,
    grade_context_prompt,
    repair_prompt,
    rewrite_query_prompt,
)
from changesrequested.agent.schemas import Analysis, ContextGrade, RewrittenQueries
from changesrequested.agent.state import (
    ChangedSymbol,
    ContextChunk,
    NodeUsage,
    Query,
    ReviewState,
)
from changesrequested.agent.trace import Tracer
from changesrequested.agent.verify import citable, verify_findings
from changesrequested.config import Settings
from changesrequested.indexing.chunkers.ast_python import linked_tests
from changesrequested.indexing.store import Chunk
from changesrequested.models.base import ModelAdapter, SchemaFailure, StructuredResult
from changesrequested.retrieval.base import Retriever

# Results asked of the retriever per query; matches the hit@8 cut in Study A.
QUERY_TOP_K = 8
# There is no tokenizer in the stack, so context size is estimated as one
# token per 4 characters, rounded up. Real counts come from the model's usage.
CHARS_PER_TOKEN = 4

logger = logging.getLogger(__name__)

ReportFormat = Literal["markdown", "json"]
Update = dict[str, Any]


@dataclass
class ReviewContext:
    repo: Path
    settings: Settings
    index_chunks: list[Chunk]  # the loaded index, in chunk id order
    retriever: Retriever | None  # None when retrieval is off
    adapter: ModelAdapter
    report_format: ReportFormat = "markdown"
    tracer: Tracer | None = None  # set to write a per-node JSONL trace
    # False for the no-retrieval mode (memorization check, evals.md): retrieve
    # adds no chunks and grading is skipped, so analyze sees an empty context.
    retrieval: bool = True


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def parse_diff(state: ReviewState, ctx: ReviewContext) -> Update:
    started = time.perf_counter()
    errors = list(state.errors)
    try:
        files = diff_parser.parse_diff(state.diff, ctx.repo)
    except diff_parser.DiffError as exc:
        files = []
        errors.append(f"parse_diff: {exc}")
    for change in files:
        if not change.parsed and change.path.endswith(".py"):
            errors.append(f"parse_diff: no symbols for {change.path} (did not parse)")
    return {
        "files": files,
        "errors": errors,
        "usage": _usage(state, "parse_diff", started),
    }


def build_queries(state: ReviewState, ctx: ReviewContext) -> Update:
    """One query per changed symbol; a hunk no symbol covers queries its text."""
    started = time.perf_counter()
    queries: list[Query] = []
    for change in state.files:
        for symbol in change.symbols:
            queries.append(Query(text=symbol_query(symbol), source=_source(symbol)))
        for hunk in change.hunks:
            if any(_covers(s, hunk.changed_lines) for s in change.symbols):
                continue
            text = "\n".join(line[1:].strip() for line in hunk.lines if line[0] in "+-")
            if text.strip():
                line = (hunk.changed_lines or [hunk.new_start])[0]
                queries.append(Query(text=text, source=f"{change.path}:{line}"))
    unique: dict[str, Query] = {}
    for query in queries:  # first source wins for identical texts
        unique.setdefault(query.text, query)
    return {
        "queries": list(unique.values()),
        "usage": _usage(state, "build_queries", started),
    }


def symbol_query(symbol: ChangedSymbol) -> str:
    parts = [symbol.name, symbol.signature]
    if symbol.docstring:
        parts.append(symbol.docstring)
    return "\n".join(parts)


def retrieve(state: ReviewState, ctx: ReviewContext) -> Update:
    """Retrieve per query, add linked tests, dedupe, cap at the token budget.

    Order of preference: each query's top result, then the tests linked to
    changed symbols, then the remaining results round-robin by rank. Chunks
    already in the state (from an earlier attempt) stay first. A chunk that
    does not fit the budget is skipped and smaller later ones may still fit.
    """
    started = time.perf_counter()
    if not ctx.retrieval:
        return {
            "chunks": [],
            "attempts": state.attempts + 1,
            "usage": _usage(state, "retrieve", started),
        }
    assert ctx.retriever is not None, "retrieval is on but there is no retriever"
    rankings = [
        [hit.chunk_id for hit in ctx.retriever.retrieve(q.text, QUERY_TOP_K)]
        for q in state.queries
    ]
    linked = _linked_test_ids(state, ctx.index_chunks)
    candidates = [r[0] for r in rankings if r] + linked
    for rank in range(1, QUERY_TOP_K):
        candidates += [r[rank] for r in rankings if len(r) > rank]

    chunks = list(state.chunks)
    seen = {c.chunk_id for c in chunks}
    used = sum(c.tokens for c in chunks)
    for chunk_id in candidates:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = ctx.index_chunks[chunk_id]
        tokens = estimate_tokens(chunk.text)
        if used + tokens > ctx.settings.context_token_budget:
            continue
        used += tokens
        reason = "linked_test" if chunk_id in linked else "query"
        chunks.append(_context_chunk(chunk_id, chunk, tokens, reason))
    return {
        "chunks": chunks,
        "attempts": state.attempts + 1,
        "usage": _usage(state, "retrieve", started),
    }


def after_retrieve(state: ReviewState, ctx: ReviewContext) -> str:
    """`grade_context`, or straight to `analyze` when retrieval is off:
    grading an empty context could only ask for more retrieval."""
    return "grade_context" if ctx.retrieval else "analyze"


def grade_context(state: ReviewState, ctx: ReviewContext) -> Update:
    """Ask the model whether the context is enough and what is missing.

    A schema failure is recorded and leaves `sufficient` as None, which
    `after_grade` treats like sufficient: the review goes on to `analyze`
    with the context it has rather than looping on a grade it cannot read.
    """
    result = ctx.adapter.generate_structured(
        grade_context_prompt(state.diff, state.chunks), ContextGrade
    )
    update: Update = {"usage": [*state.usage, _model_usage("grade_context", result)]}
    if result.output is None:
        update["errors"] = [*state.errors, _schema_error("grade_context", result)]
        update["sufficient"] = None
        update["missing"] = []
    else:
        update["sufficient"] = result.output.sufficient
        update["missing"] = result.output.missing
    return update


def after_grade(state: ReviewState, ctx: ReviewContext) -> str:
    """`analyze` when the context is sufficient (or ungraded) or attempts hit
    the cap, else `rewrite_query`."""
    if state.sufficient is False and state.attempts < ctx.settings.max_attempts:
        return "rewrite_query"
    return "analyze"


def rewrite_query(state: ReviewState, ctx: ReviewContext) -> Update:
    """Turn the missing-information list into queries for the next retrieval.

    New queries are appended to the old ones (identical texts kept once), so
    the report lists every query run. Rerunning an old query adds nothing:
    retrieval is deterministic and its hits are already in the context or did
    not fit the budget. A schema failure is recorded and adds no queries.
    """
    result = ctx.adapter.generate_structured(
        rewrite_query_prompt(state.diff, state.missing), RewrittenQueries
    )
    update: Update = {"usage": [*state.usage, _model_usage("rewrite_query", result)]}
    if result.output is None:
        update["errors"] = [*state.errors, _schema_error("rewrite_query", result)]
        return update
    queries = list(state.queries)
    seen = {q.text for q in queries}
    source = f"rewrite_query:{state.attempts}"
    for text in result.output.queries:
        if text.strip() and text not in seen:
            seen.add(text)
            queries.append(Query(text=text, source=source))
    update["queries"] = queries
    return update


def analyze(state: ReviewState, ctx: ReviewContext) -> Update:
    """One structured call, plus one repair call if the output fails validation.

    The repair prompt shows the original request, the invalid output and the
    validation error. If the repair also fails, there are no findings and
    `fallback` is set. `schema_fail` records a first-try failure either way.
    """
    prompt = analyze_prompt(state.diff, state.chunks)
    result = ctx.adapter.generate_structured(prompt, Analysis)
    usage = [*state.usage, _model_usage("analyze", result)]
    if result.output is not None:
        return {"usage": usage, "findings": result.output.findings}

    failure = result.failure or SchemaFailure(raw_text="", error="no output")
    errors = [*state.errors, f"analyze: schema failure: {failure.error}"]
    repair = ctx.adapter.generate_structured(
        repair_prompt(prompt, failure.raw_text, failure.error), Analysis
    )
    usage.append(_model_usage("analyze_repair", repair))
    update: Update = {"usage": usage, "errors": errors, "schema_fail": True}
    if repair.output is not None:
        return {**update, "findings": repair.output.findings, "repaired": True}
    error = repair.failure.error if repair.failure else "no output"
    errors.append(f"analyze: repair failed: {error}")
    return {**update, "findings": [], "fallback": True}


def verify(state: ReviewState, ctx: ReviewContext) -> Update:
    """Drop findings whose file, line or evidence id is not citable; log each."""
    started = time.perf_counter()
    allowed = citable(state.files, state.chunks)
    kept, dropped, counts = verify_findings(state.findings, allowed)
    for item in dropped:
        f = item.finding
        logger.warning(
            "verify: dropped %s:%s evidence=%s (%s)",
            f.file,
            f.line,
            f.evidence_chunk_ids,
            ", ".join(item.reasons),
        )
    return {
        "findings": kept,
        "dropped_findings": dropped,
        "citations": counts,
        "usage": _usage(state, "verify", started),
    }


def render(state: ReviewState, ctx: ReviewContext) -> Update:
    started = time.perf_counter()
    if ctx.report_format == "json":
        report = render_json(state, ctx.adapter.entry.model)
    else:
        report = render_markdown(state, ctx.adapter.entry.model)
    return {"report": report, "usage": _usage(state, "render", started)}


def render_markdown(state: ReviewState, model: str) -> str:
    by_id = {c.chunk_id: c for c in state.chunks}
    tokens = sum(c.tokens for c in state.chunks)
    summary = (
        f"Model: {model} | index: {state.index_id} | "
        f"context: {len(state.chunks)} chunks, ~{tokens} tokens (estimated)"
    )
    out = [
        "# Review",
        "",
        summary,
        "",
        f"## Findings ({len(state.findings)})",
        "",
    ]
    if not state.findings:
        out += ["No findings.", ""]
    for n, finding in enumerate(state.findings, 1):
        out += [
            f"### {n}. {finding.file}:{finding.line} ({finding.severity})",
            "",
            finding.claim,
            "",
            f"- Evidence: {_evidence(finding.evidence_chunk_ids, by_id)}",
            f"- Suggested test: {finding.suggested_test}",
            "",
        ]
    out += _receipts(state, by_id)
    if state.errors:
        out += ["## Errors", "", *[f"- {error}" for error in state.errors], ""]
    out += [
        "## Usage",
        "",
        "| Node | Tokens in | Tokens out | Latency (s) |",
        "| --- | ---: | ---: | ---: |",
        *[
            f"| {u.node} | {u.tokens_in} | {u.tokens_out} | {u.latency_s:.3f} |"
            for u in state.usage
        ],
    ]
    return "\n".join(out) + "\n"


def render_json(state: ReviewState, model: str) -> str:
    report = {
        "model": model,
        "index_id": state.index_id,
        "findings": [f.model_dump() for f in state.findings],
        "dropped_findings": [d.model_dump() for d in state.dropped_findings],
        "citations": state.citations.model_dump(),
        "schema_fail": state.schema_fail,
        "repaired": state.repaired,
        "fallback": state.fallback,
        "errors": state.errors,
        "queries": [q.model_dump() for q in state.queries],
        "context": [c.model_dump(exclude={"text"}) for c in state.chunks],
        "attempts": state.attempts,
        "usage": [u.model_dump() for u in state.usage],
    }
    return json.dumps(report, indent=2) + "\n"


def _receipts(state: ReviewState, by_id: dict[int, ContextChunk]) -> list[str]:
    """The verifier's section: citation counts and every dropped finding."""
    c = state.citations
    counts = (
        f"Citations valid before dropping: files {c.files_valid}/{c.files_checked}, "
        f"lines {c.lines_valid}/{c.lines_checked}, "
        f"evidence ids {c.evidence_valid}/{c.evidence_checked}."
    )
    out = [f"## Receipts ({len(state.dropped_findings)} dropped)", "", counts, ""]
    for item in state.dropped_findings:
        f = item.finding
        out.append(
            f"- Dropped {f.file}:{f.line} ({f.severity}; {', '.join(item.reasons)}): "
            f"{f.claim} Evidence: {_evidence(f.evidence_chunk_ids, by_id)}"
        )
    if state.dropped_findings:
        out.append("")
    if state.fallback:
        out += ["Analysis output failed validation twice: no findings (fallback).", ""]
    elif state.repaired:
        out += ["Analysis output failed validation once and was repaired.", ""]
    return out


def _evidence(ids: list[int], by_id: dict[int, ContextChunk]) -> str:
    if not ids:
        return "none cited"
    parts = []
    for chunk_id in ids:
        chunk = by_id.get(chunk_id)
        if chunk is None:
            parts.append(f"chunk {chunk_id} (not in context)")
        else:
            symbol = f" {chunk.symbol}" if chunk.symbol else ""
            parts.append(
                f"chunk {chunk_id} ({chunk.file}:{chunk.start_line}-"
                f"{chunk.end_line}{symbol})"
            )
    return ", ".join(parts)


def _model_usage(node: str, result: StructuredResult[Any]) -> NodeUsage:
    return NodeUsage(
        node=node,
        tokens_in=result.usage.tokens_in,
        tokens_out=result.usage.tokens_out,
        latency_s=result.latency_s,
        cached=result.cached,
    )


def _schema_error(node: str, result: StructuredResult[Any]) -> str:
    error = result.failure.error if result.failure else "no output"
    return f"{node}: schema failure: {error}"


def _usage(state: ReviewState, node: str, started: float) -> list[NodeUsage]:
    latency = time.perf_counter() - started
    return [*state.usage, NodeUsage(node=node, latency_s=latency)]


def _source(symbol: ChangedSymbol) -> str:
    return f"{symbol.file}::{symbol.name}"


def _covers(symbol: ChangedSymbol, lines: list[int]) -> bool:
    return any(symbol.start_line <= n <= symbol.end_line for n in lines)


def _linked_test_ids(state: ReviewState, index_chunks: list[Chunk]) -> list[int]:
    """Ids of test chunks linked to the changed symbols' chunks in the index."""
    # linked_tests returns objects from index_chunks, so identity maps to ids.
    ids_by_object = {id(chunk): i for i, chunk in enumerate(index_chunks)}
    changed = {(s.file, s.name) for f in state.files for s in f.symbols}
    found: list[int] = []
    for chunk in index_chunks:
        if (chunk.file, chunk.symbol) not in changed:
            continue
        for test in linked_tests(index_chunks, chunk):
            chunk_id = ids_by_object[id(test)]
            if chunk_id not in found:
                found.append(chunk_id)
    return found


def _context_chunk(
    chunk_id: int, chunk: Chunk, tokens: int, reason: Literal["query", "linked_test"]
) -> ContextChunk:
    return ContextChunk(
        chunk_id=chunk_id,
        file=chunk.file,
        symbol=chunk.symbol,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        text=chunk.text,
        reason=reason,
        tokens=tokens,
    )
