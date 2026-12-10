import json
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from changesrequested.agent.diff import DiffError, parse_diff, parse_unified_diff
from changesrequested.agent.graph import (
    IndexNotFoundError,
    build_graph,
    load_context,
    run_review,
)
from changesrequested.agent.nodes import (
    ReviewContext,
    build_queries,
    estimate_tokens,
    retrieve,
    verify,
)
from changesrequested.agent.prompts import (
    analyze_prompt,
    grade_context_prompt,
    repair_prompt,
)
from changesrequested.agent.schemas import Finding
from changesrequested.agent.state import CitationCounts, ReviewState
from changesrequested.agent.trace import MAX_STRING_CHARS, Tracer
from changesrequested.cli import app
from changesrequested.config import MockModel, Settings
from changesrequested.evals.cases import load_seeded_bugs
from changesrequested.evals.edits import build_diff
from changesrequested.indexing.build import chunk_repo, index_dir
from changesrequested.indexing.store import write_store
from changesrequested.models.factory import make_adapter
from changesrequested.retrieval.base import Retriever, ScoredChunk

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_REPO = FIXTURES / "smoke_repo"
SMOKE_DATA = FIXTURES / "smoke_data"
RESPONSES = SMOKE_DATA / "mock_responses.json"
INVOICES = "ledger/invoices.py"
SETTINGS = Settings(retriever="bm25")
SUFFICIENT = {"sufficient": True, "missing": []}  # canned ContextGrade

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def index_root(tmp_path: Path) -> Path:
    """The smoke repo's AST index, with placeholder vectors (BM25 needs none).

    Chunk ids are deterministic: files in sorted path order, chunks in file
    order. mock_responses.json cites ids 2 (fees.py late_fee_cents) and 10
    (test_overdue_invoice_owes_balance_plus_fee); see test_canned_evidence_ids.
    """
    root = tmp_path / "indexes"
    chunks = chunk_repo(SMOKE_REPO, "ast", SETTINGS)
    write_store(
        index_dir("smoke_repo", "ast", root), chunks, np.zeros((len(chunks), 4))
    )
    return root


def smoke_diffs() -> tuple[str, str]:
    bug, clean = load_seeded_bugs(SMOKE_DATA / "manifest.jsonl")
    return (
        build_diff(SMOKE_REPO, bug.edits, context=3),
        build_diff(SMOKE_REPO, clean.edits, context=3),
    )


def context(
    index_root: Path,
    responses: Path = RESPONSES,
    settings: Settings = SETTINGS,
    report_format: str = "markdown",
) -> tuple[ReviewContext, str]:
    entry = MockModel(name="mock", provider="mock", model="mock-1", responses=responses)
    adapter = make_adapter(entry, cache_dir=None)
    return load_context(
        SMOKE_REPO,
        "ast",
        settings,
        adapter,
        report_format,  # type: ignore[arg-type]
        index_root=index_root,
    )


def parsed_state(diff: str) -> ReviewState:
    return ReviewState(
        diff=diff, index_id="smoke_repo/ast", files=parse_diff(diff, SMOKE_REPO)
    )


# parse_diff


def test_parse_diff_finds_the_changed_function() -> None:
    bug_diff, _ = smoke_diffs()

    [change] = parse_diff(bug_diff, SMOKE_REPO)

    assert (change.path, change.status, change.parsed) == (INVOICES, "modified", True)
    assert [h.added for h in change.hunks] == [[25]]
    [symbol] = change.symbols
    assert symbol.name == "amount_owed_cents"
    assert (symbol.start_line, symbol.end_line) == (20, 25)
    assert (
        symbol.signature
        == "def amount_owed_cents(invoice: Invoice, today: date) -> int:"
    )
    assert (
        symbol.docstring == "Balance plus any late fee. A settled invoice owes nothing."
    )


def test_parse_diff_credits_the_innermost_symbol() -> None:
    _, clean_diff = smoke_diffs()

    [change] = parse_diff(clean_diff, SMOKE_REPO)

    assert [s.name for s in change.symbols] == ["Invoice.balance_cents"]
    assert change.symbols[0].docstring == "What is still unpaid, in cents."


def test_class_level_change_marks_the_class() -> None:
    diff = (
        f"--- a/{INVOICES}\n+++ b/{INVOICES}\n"
        "@@ -14 +14 @@\n-    paid_cents: int = 0\n+    paid_cents: int = 1\n"
    )

    [change] = parse_diff(diff, SMOKE_REPO)

    assert [(s.name, s.kind, s.start_line) for s in change.symbols] == [
        ("Invoice", "class", 9)
    ]


def test_pure_deletion_points_at_the_line_before() -> None:
    diff = (
        f"--- a/{INVOICES}\n+++ b/{INVOICES}\n"
        "@@ -23,2 +22,0 @@\n-    if balance <= 0:\n-        return 0\n"
    )

    [change] = parse_diff(diff, SMOKE_REPO)

    assert change.hunks[0].deleted_at == [22]
    assert [s.name for s in change.symbols] == ["amount_owed_cents"]


def test_unparseable_result_keeps_files_and_hunks() -> None:
    diff = (
        f"--- a/{INVOICES}\n+++ b/{INVOICES}\n"
        "@@ -25 +25 @@\n-    return balance + late_fee_cents(today, invoice.due)\n"
        "+    return balance +\n"
    )

    [change] = parse_diff(diff, SMOKE_REPO)

    assert not change.parsed
    assert change.symbols == []
    assert change.hunks[0].added == [25]


def test_hunk_that_does_not_match_the_checkout_is_unparsed() -> None:
    diff = f"--- a/{INVOICES}\n+++ b/{INVOICES}\n@@ -1 +1 @@\n-not this line\n+x\n"

    [change] = parse_diff(diff, SMOKE_REPO)

    assert not change.parsed
    assert len(change.hunks) == 1


def test_added_and_deleted_files() -> None:
    diff = (
        "diff --git a/ledger/new.py b/ledger/new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n+++ b/ledger/new.py\n"
        "@@ -0,0 +1,2 @@\n+def fresh():\n+    return 1\n"
        "diff --git a/ledger/fees.py b/ledger/fees.py\n"
        "deleted file mode 100644\n"
        "--- a/ledger/fees.py\n+++ /dev/null\n"
        '@@ -1 +0,0 @@\n-"""Late fees for unpaid invoices."""\n'
    )

    added, deleted = parse_diff(diff, SMOKE_REPO)

    assert (added.path, added.status) == ("ledger/new.py", "added")
    assert [s.name for s in added.symbols] == ["fresh"]
    assert (deleted.path, deleted.status, deleted.symbols) == (
        "ledger/fees.py",
        "deleted",
        [],
    )


def test_plain_diff_headers_and_removed_line_starting_with_dashes() -> None:
    diff = (
        "--- ledger/a.py\t2026-01-01 00:00:00\n"
        "+++ ledger/a.py\t2026-01-02 00:00:00\n"
        "@@ -1,2 +1 @@\n"
        "--- not a header\n"
        " keep\n"
        "\\ No newline at end of file\n"
    )

    [raw] = parse_unified_diff(diff)

    assert (raw.old_path, raw.new_path) == ("ledger/a.py", "ledger/a.py")
    assert raw.hunks[0].lines == ["--- not a header", " keep"]


def test_not_a_diff_raises() -> None:
    with pytest.raises(DiffError):
        parse_unified_diff("hello\n")


# build_queries and retrieve


def test_one_query_per_changed_symbol() -> None:
    bug_diff, _ = smoke_diffs()

    update = build_queries(parsed_state(bug_diff), None)  # type: ignore[arg-type]

    [query] = update["queries"]
    assert query.source == f"{INVOICES}::amount_owed_cents"
    assert query.text == (
        "amount_owed_cents\n"
        "def amount_owed_cents(invoice: Invoice, today: date) -> int:\n"
        "Balance plus any late fee. A settled invoice owes nothing."
    )


def test_hunk_outside_any_symbol_queries_its_text() -> None:
    diff = (
        "--- a/ledger/fees.py\n+++ b/ledger/fees.py\n"
        "@@ -6 +6 @@\n-DAILY_FEE_CENTS = 25\n+DAILY_FEE_CENTS = 30\n"
    )

    update = build_queries(parsed_state(diff), None)  # type: ignore[arg-type]

    [query] = update["queries"]
    assert query.source == "ledger/fees.py:6"
    assert query.text == "DAILY_FEE_CENTS = 25\nDAILY_FEE_CENTS = 30"


def test_retrieve_adds_linked_tests_and_dedupes(index_root: Path) -> None:
    ctx, _ = context(index_root)
    bug_diff, _ = smoke_diffs()
    state = parsed_state(bug_diff)
    state = state.model_copy(update=build_queries(state, ctx))

    chunks = retrieve(state, ctx)["chunks"]

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert 2 in ids  # late_fee_cents, found by BM25
    linked = {c.chunk_id for c in chunks if c.reason == "linked_test"}
    assert linked == {10, 11}  # the tests that call amount_owed_cents


def test_retrieve_caps_context_at_the_token_budget(index_root: Path) -> None:
    budget = 120
    ctx, _ = context(
        index_root, settings=Settings(retriever="bm25", context_token_budget=budget)
    )
    bug_diff, _ = smoke_diffs()
    state = parsed_state(bug_diff)
    state = state.model_copy(update=build_queries(state, ctx))

    update = retrieve(state, ctx)

    assert update["chunks"]
    assert sum(c.tokens for c in update["chunks"]) <= budget
    assert all(c.tokens == estimate_tokens(c.text) for c in update["chunks"])
    assert update["attempts"] == 1


def test_estimate_is_four_characters_per_token() -> None:
    assert [estimate_tokens(t) for t in ["", "abc", "abcd", "abcde"]] == [0, 1, 1, 2]


def test_prompt_labels_chunks_with_id_file_and_lines(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)
    prompt = analyze_prompt(state.diff, state.chunks)

    assert "late_fee_cents(invoice.due, today)" in prompt
    assert "### chunk 2: ledger/fees.py lines 10-18 (late_fee_cents)" in prompt


# The whole graph


def test_graph_runs_end_to_end_and_catches_the_seeded_bug(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert state.errors == []
    [finding] = state.findings
    assert (finding.file, finding.line, finding.severity) == (INVOICES, 25, "high")
    retrieved = {c.chunk_id for c in state.chunks}
    assert set(finding.evidence_chunk_ids) <= retrieved
    assert [u.node for u in state.usage] == [
        "parse_diff",
        "build_queries",
        "retrieve",
        "grade_context",
        "rewrite_query",
        "retrieve",
        "grade_context",
        "analyze",
        "verify",
        "render",
    ]
    assert state.dropped_findings == []
    assert (state.schema_fail, state.repaired, state.fallback) == (False, False, False)
    analyze_usage = state.usage[-3]
    assert analyze_usage.node == "analyze"
    assert analyze_usage.tokens_in > 0 and analyze_usage.tokens_out > 0
    assert state.report.startswith("# Review\n")
    assert "### 1. ledger/invoices.py:25 (high)" in state.report
    assert "chunk 2 (ledger/fees.py:10-18 late_fee_cents)" in state.report


def test_canned_evidence_ids_name_the_cited_chunks(index_root: Path) -> None:
    ctx, _ = context(index_root)
    canned = json.loads(RESPONSES.read_text())["Analysis"][0]["responses"][0]
    [finding] = canned["findings"]

    cited = [ctx.index_chunks[i] for i in finding["evidence_chunk_ids"]]

    assert [(c.file, c.symbol) for c in cited] == [
        ("ledger/fees.py", "late_fee_cents"),
        ("tests/test_invoices.py", "test_overdue_invoice_owes_balance_plus_fee"),
    ]


def test_clean_diff_gives_no_findings(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    _, clean_diff = smoke_diffs()

    state = run_review(ctx, clean_diff, index_id)

    assert state.findings == []
    assert state.errors == []
    assert "No findings." in state.report


def test_failed_repair_sets_fallback_and_the_graph_finishes(
    index_root: Path, tmp_path: Path
) -> None:
    responses = tmp_path / "bad.json"
    responses.write_text(  # "not json" answers every Analysis call
        json.dumps({"ContextGrade": [SUFFICIENT], "Analysis": ["not json"]})
    )
    ctx, index_id = context(index_root, responses=responses)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert state.findings == []
    assert (state.schema_fail, state.repaired, state.fallback) == (True, False, True)
    assert len(state.errors) == 2
    assert state.errors[0].startswith("analyze: schema failure:")
    assert state.errors[1].startswith("analyze: repair failed:")
    nodes = [u.node for u in state.usage]
    assert nodes.count("analyze") == 1 and nodes.count("analyze_repair") == 1
    assert "## Errors" in state.report
    assert "(fallback)" in state.report


def test_one_repair_attempt_shows_the_error_and_can_succeed(
    index_root: Path, tmp_path: Path
) -> None:
    canned = json.loads(RESPONSES.read_text())["Analysis"][0]["responses"][0]
    responses = tmp_path / "repair.json"
    responses.write_text(
        json.dumps(
            {
                "ContextGrade": [SUFFICIENT],
                "Analysis": [
                    # only the repair prompt contains this
                    {"if_prompt_contains": "failed validation", "responses": [canned]},
                    {"responses": ['{"findings": "oops"}']},
                ],
            }
        )
    )
    ctx, index_id = context(index_root, responses=responses)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert (state.schema_fail, state.repaired, state.fallback) == (True, True, False)
    [finding] = state.findings
    assert (finding.file, finding.line) == (INVOICES, 25)
    assert nodes_run(state)[-4:] == ["analyze", "analyze_repair", "verify", "render"]
    assert len(state.errors) == 1
    assert state.errors[0].startswith("analyze: schema failure:")
    assert "was repaired" in state.report


def test_repair_prompt_has_request_output_and_error() -> None:
    prompt = repair_prompt("REQUEST", '{"findings": "oops"}', "findings: not a list")

    assert prompt.startswith("REQUEST\n")
    assert '{"findings": "oops"}' in prompt
    assert "findings: not a list" in prompt
    assert "corrected JSON only" in prompt


# verify (receipts)


def fake_finding(**changes: Any) -> Finding:
    base = {
        "file": INVOICES,
        "line": 25,
        "severity": "high",
        "claim": "c",
        "evidence_chunk_ids": [2],
        "suggested_test": "t",
    }
    return Finding.model_validate({**base, **changes})


def verified(index_root: Path, findings: list[Finding]) -> dict[str, Any]:
    ctx, _ = context(index_root)
    bug_diff, _ = smoke_diffs()
    state = parsed_state(bug_diff)
    state = state.model_copy(update=build_queries(state, ctx))
    state = state.model_copy(update=retrieve(state, ctx))
    return verify(state.model_copy(update={"findings": findings}), ctx)


def test_fake_citations_are_dropped_with_reasons(
    index_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    valid = fake_finding()
    fakes = [
        fake_finding(evidence_chunk_ids=[2, 999]),  # invented evidence id
        fake_finding(file="ledger/nowhere.py"),  # not in the diff or context
        fake_finding(line=500),  # outside every hunk and chunk range
    ]

    with caplog.at_level("WARNING"):
        update = verified(index_root, [valid, *fakes])

    assert update["findings"] == [valid]
    assert [(d.finding, d.reasons) for d in update["dropped_findings"]] == [
        (fakes[0], ["bad_evidence"]),
        (fakes[1], ["bad_file", "bad_line"]),
        (fakes[2], ["bad_line"]),
    ]
    assert caplog.text.count("verify: dropped") == 3


def test_citation_counts_are_taken_before_dropping(index_root: Path) -> None:
    findings = [
        fake_finding(evidence_chunk_ids=[2, 10]),
        fake_finding(file="ledger/nowhere.py", evidence_chunk_ids=[999]),
        fake_finding(evidence_chunk_ids=[]),  # diff alone: valid, nothing to check
    ]

    counts = verified(index_root, findings)["citations"]

    assert counts == CitationCounts(
        findings=3,
        files_checked=3,
        files_valid=2,
        lines_checked=3,
        lines_valid=2,
        evidence_checked=3,
        evidence_valid=2,
    )


def test_line_in_a_retrieved_chunk_of_another_file_is_valid(index_root: Path) -> None:
    # chunk 2 is ledger/fees.py lines 10-18; fees.py is not in the diff
    finding = fake_finding(file="ledger/fees.py", line=12)

    update = verified(index_root, [finding])

    assert update["findings"] == [finding]


def test_dropped_finding_is_in_the_receipts_section(
    index_root: Path, tmp_path: Path
) -> None:
    canned = json.loads(RESPONSES.read_text())["Analysis"][0]["responses"][0]
    fake = {**canned["findings"][0], "file": "ledger/ghost.py", "line": 3}
    responses = tmp_path / "fake.json"
    responses.write_text(
        json.dumps(
            {
                "ContextGrade": [SUFFICIENT],
                "Analysis": [{"findings": [*canned["findings"], fake]}],
            }
        )
    )
    ctx, index_id = context(index_root, responses=responses)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert [f.file for f in state.findings] == [INVOICES]
    [dropped] = state.dropped_findings
    assert dropped.reasons == ["bad_file", "bad_line"]
    assert "## Receipts (1 dropped)" in state.report
    assert "- Dropped ledger/ghost.py:3 (high; bad_file, bad_line)" in state.report
    assert "files 1/2, lines 1/2, evidence ids 4/4" in state.report


def test_json_report(index_root: Path) -> None:
    ctx, index_id = context(index_root, report_format="json")
    bug_diff, _ = smoke_diffs()

    report = json.loads(run_review(ctx, bug_diff, index_id).report)

    assert report["index_id"] == "smoke_repo/ast"
    assert report["findings"][0]["evidence_chunk_ids"] == [2, 10]
    assert all("text" not in c for c in report["context"])
    assert report["dropped_findings"] == []
    assert report["citations"]["evidence_valid"] == 2
    assert (report["schema_fail"], report["repaired"], report["fallback"]) == (
        False,
        False,
        False,
    )
    # render cannot time itself into its own report
    assert [u["node"] for u in report["usage"]][-1] == "verify"


# Context grading and the retry loop


class RecordingRetriever:
    """Wraps a retriever and records every query it is asked."""

    def __init__(self, inner: Retriever) -> None:
        self.inner = inner
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.queries.append(query)
        return self.inner.retrieve(query, k)


def nodes_run(state: ReviewState) -> list[str]:
    return [u.node for u in state.usage]


def write_responses(tmp_path: Path, grades: list[Any]) -> Path:
    path = tmp_path / "responses.json"
    path.write_text(
        json.dumps(
            {
                "ContextGrade": grades,
                "RewrittenQueries": [{"queries": ["DAILY_FEE_CENTS"]}],
                "Analysis": [{"findings": []}],
            }
        )
    )
    return path


def test_insufficient_grade_forces_one_retry(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    ctx.retriever = recorder = RecordingRetriever(ctx.retriever)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert state.attempts == 2
    assert nodes_run(state).count("rewrite_query") == 1
    assert nodes_run(state).count("grade_context") == 2
    assert state.sufficient is True
    assert state.missing == []
    rewritten = "def late_fee_cents(today: date, due: date) -> int"
    assert [(q.text, q.source) for q in state.queries[1:]] == [
        (rewritten, "rewrite_query:1")
    ]
    # Round 1 ran the original query; round 2 ran the old one and the new one.
    original = state.queries[0].text
    assert recorder.queries == [original, original, rewritten]
    usage = {u.node: u for u in state.usage}
    assert usage["grade_context"].tokens_in > 0
    assert usage["rewrite_query"].tokens_out > 0
    assert state.errors == []


def test_sufficient_grade_goes_straight_to_analyze(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    _, clean_diff = smoke_diffs()

    state = run_review(ctx, clean_diff, index_id)

    assert state.attempts == 1
    assert state.sufficient is True
    assert nodes_run(state)[2:] == [
        "retrieve",
        "grade_context",
        "analyze",
        "verify",
        "render",
    ]


def test_attempts_stop_at_the_configured_cap(index_root: Path, tmp_path: Path) -> None:
    never = {"sufficient": False, "missing": ["the fee schedule"]}
    responses = write_responses(tmp_path, [never])
    for cap in (2, 3):
        settings = Settings(retriever="bm25", max_attempts=cap)
        ctx, index_id = context(index_root, responses=responses, settings=settings)
        bug_diff, _ = smoke_diffs()

        state = run_review(ctx, bug_diff, index_id)

        assert state.attempts == cap
        assert nodes_run(state).count("retrieve") == cap
        assert nodes_run(state).count("rewrite_query") == cap - 1
        assert nodes_run(state)[-3:] == ["analyze", "verify", "render"]
        # The last grade is kept: the review went ahead on insufficient context.
        assert state.sufficient is False
        assert state.missing == ["the fee schedule"]


def test_grading_schema_failure_goes_on_to_analyze(
    index_root: Path, tmp_path: Path
) -> None:
    responses = write_responses(tmp_path, ["not json"])
    ctx, index_id = context(index_root, responses=responses)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert state.attempts == 1
    assert state.sufficient is None
    assert "rewrite_query" not in nodes_run(state)
    assert nodes_run(state)[-3:] == ["analyze", "verify", "render"]
    [error] = state.errors
    assert error.startswith("grade_context: schema failure:")


def test_rewrite_schema_failure_is_recorded_and_the_loop_ends(
    index_root: Path, tmp_path: Path
) -> None:
    responses = tmp_path / "responses.json"
    responses.write_text(
        json.dumps(
            {
                "ContextGrade": [{"sufficient": False, "missing": ["x"]}],
                "RewrittenQueries": ["not json"],
                "Analysis": [{"findings": []}],
            }
        )
    )
    ctx, index_id = context(index_root, responses=responses)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)

    assert state.attempts == 2
    assert len(state.queries) == 1  # no new queries
    [error] = state.errors
    assert error.startswith("rewrite_query: schema failure:")


def test_grade_prompt_shows_the_diff_and_labeled_chunks(index_root: Path) -> None:
    ctx, index_id = context(index_root)
    bug_diff, _ = smoke_diffs()

    state = run_review(ctx, bug_diff, index_id)
    prompt = grade_context_prompt(state.diff, state.chunks)

    assert "late_fee_cents(invoice.due, today)" in prompt
    assert "### chunk 2: ledger/fees.py lines 10-18 (late_fee_cents)" in prompt
    assert '"missing"' in prompt


def test_graph_has_the_skeleton_nodes(index_root: Path) -> None:
    ctx, _ = context(index_root)

    nodes = set(build_graph(ctx).get_graph().nodes)

    assert {
        "parse_diff",
        "build_queries",
        "retrieve",
        "grade_context",
        "rewrite_query",
        "analyze",
        "verify",
        "render",
    } <= nodes


def test_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError, match="chreq index"):
        context(tmp_path / "nowhere")


# CLI


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "settings": {"retriever": "bm25"},
                "models": [
                    {
                        "name": "mock-main",
                        "provider": "mock",
                        "model": "mock-1",
                        "responses": str(RESPONSES),
                    }
                ],
            }
        )
    )
    return path


def review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str):
    monkeypatch.chdir(tmp_path)  # index lookup and response cache are relative
    monkeypatch.setenv("CHREQ_CONFIG", str(write_config(tmp_path)))
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(smoke_diffs()[0])
    args = ["review", "--diff", str(diff_file), "--repo", str(SMOKE_REPO)]
    return runner.invoke(app, [*args, "--model", "mock-main", *extra])


def test_cli_prints_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    result = review(tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    assert "### 1. ledger/invoices.py:25 (high)" in result.output


def test_cli_json_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    result = review(tmp_path, monkeypatch, "--format", "json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["findings"][0]["line"] == 25


def test_cli_without_index_says_to_run_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = review(tmp_path, monkeypatch, "--chunker", "naive")

    assert result.exit_code == 1
    assert "chreq index" in result.output


def test_cli_unknown_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHREQ_CONFIG", str(write_config(tmp_path)))
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(smoke_diffs()[0])

    result = runner.invoke(
        app,
        ["review", "--diff", str(diff_file), "--repo", str(SMOKE_REPO), "--model", "x"],
    )

    assert result.exit_code == 1
    assert "unknown model" in result.output


# Traces


def traced_review(
    index_root: Path, path: Path, responses: Path = RESPONSES, run_id: str = "r1"
) -> ReviewState:
    ctx, index_id = context(index_root, responses=responses)
    ctx.tracer = Tracer(path, run_id=run_id)
    return run_review(ctx, smoke_diffs()[0], index_id)


def read_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_trace_has_one_line_per_node_run_with_its_usage(
    index_root: Path, tmp_path: Path
) -> None:
    path = tmp_path / "traces" / "run.jsonl"

    state = traced_review(index_root, path)

    lines = read_trace(path)
    # The canned grades force one retry, so retrieve and grading run twice.
    assert [line["node"] for line in lines] == nodes_run(state)
    assert nodes_run(state) == [
        "parse_diff",
        "build_queries",
        "retrieve",
        "grade_context",
        "rewrite_query",
        "retrieve",
        "grade_context",
        "analyze",
        "verify",
        "render",
    ]
    assert [line["step"] for line in lines] == list(range(len(lines)))
    assert {line["run_id"] for line in lines} == {"r1"}
    for line, usage in zip(lines, state.usage, strict=True):
        assert (
            line["tokens_in"],
            line["tokens_out"],
            line["latency_s"],
            line["cached"],
        ) == (usage.tokens_in, usage.tokens_out, usage.latency_s, usage.cached)
    assert lines[3]["tokens_in"] > 0
    assert lines[7]["output"]["findings"][0]["line"] == 25
    assert all("usage" not in line["output"] for line in lines)


def test_trace_truncates_long_strings(index_root: Path, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"

    state = traced_review(index_root, path)

    traced_chunks = read_trace(path)[2]["output"]["chunks"]
    assert any(c["text"].endswith(" chars]") for c in traced_chunks)
    for chunk, traced_chunk in zip(state.chunks, traced_chunks, strict=False):
        if len(chunk.text) > MAX_STRING_CHARS:
            assert traced_chunk["text"] == (
                f"{chunk.text[:MAX_STRING_CHARS]}...[{len(chunk.text)} chars]"
            )
        else:
            assert traced_chunk["text"] == chunk.text


def test_trace_input_hashes_are_stable_across_identical_runs(
    index_root: Path, tmp_path: Path
) -> None:
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"

    traced_review(index_root, first, run_id="a")
    traced_review(index_root, second, run_id="b")

    hashes = [line["input_hash"] for line in read_trace(first)]
    assert hashes == [line["input_hash"] for line in read_trace(second)]
    assert len(set(hashes)) == len(hashes)  # every node saw a different state


def test_trace_gives_the_repair_its_own_line(index_root: Path, tmp_path: Path) -> None:
    responses = tmp_path / "bad.json"
    responses.write_text(
        json.dumps({"ContextGrade": [SUFFICIENT], "Analysis": ["not json"]})
    )
    path = tmp_path / "run.jsonl"

    state = traced_review(index_root, path, responses=responses)

    lines = read_trace(path)
    assert [line["node"] for line in lines] == nodes_run(state)
    analyze, repair = lines[-4], lines[-3]
    assert (analyze["node"], repair["node"]) == ("analyze", "analyze_repair")
    assert analyze["output"]["fallback"] is True
    assert repair["output"] is None
    assert repair["input_hash"] == analyze["input_hash"]
    assert repair["tokens_out"] == state.usage[-3].tokens_out > 0


def test_no_trace_file_without_a_tracer(index_root: Path, tmp_path: Path) -> None:
    ctx, index_id = context(index_root)
    before = sorted(tmp_path.rglob("*"))

    run_review(ctx, smoke_diffs()[0], index_id)

    assert ctx.tracer is None
    assert sorted(tmp_path.rglob("*")) == before


def test_cli_trace_flag_writes_the_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    path = tmp_path / "out" / "trace.jsonl"

    result = review(tmp_path, monkeypatch, "--trace", str(path))

    assert result.exit_code == 0, result.output
    lines = read_trace(path)
    assert lines[0]["node"] == "parse_diff" and lines[-1]["node"] == "render"
    assert len({line["run_id"] for line in lines}) == 1


def test_cli_without_trace_flag_writes_no_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    result = review(tmp_path, monkeypatch)

    assert result.exit_code == 0, result.output
    assert not [p for p in tmp_path.rglob("*.jsonl") if "indexes" not in p.parts]


def test_rerank_setting_selects_the_reranking_retriever(index_root: Path) -> None:
    from changesrequested.retrieval.rerank import RerankRetriever

    settings = Settings(
        retriever="hybrid", rerank=True, rerank_model="fake/reranker"
    )
    ctx, _ = context(index_root, settings=settings)
    assert isinstance(ctx.retriever, RerankRetriever)
