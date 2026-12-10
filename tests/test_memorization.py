"""CR-39: the completion probe and the review graph's no-retrieval mode."""

import json
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from click import unstyle
from typer.testing import CliRunner

from changesrequested.agent.graph import load_context, run_review
from changesrequested.cli import app
from changesrequested.config import MockModel, Settings
from changesrequested.evals import memorization, study_b
from changesrequested.evals.cases import EvalDataError, load_seeded_bugs
from changesrequested.evals.edits import build_diff
from changesrequested.indexing.build import chunk_repo, index_dir
from changesrequested.indexing.store import write_store
from changesrequested.models.factory import make_adapter

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_REPO = FIXTURES / "smoke_repo"
MANIFEST = FIXTURES / "review_eval" / "manifest.jsonl"
REVIEW_RESPONSES = FIXTURES / "review_eval" / "mock_responses.json"
SETTINGS = Settings(retriever="bm25")

# ledger/fees.py lines 10-18: 9 lines, so 4 are shown and 5 expected.
FEE_SHOWN_LAST = '    No fee inside the grace period; after it, a daily fee up to a cap.'
FEE_NEXT = [
    '    """',
    "    days_late = (today - due).days - GRACE_DAYS",
    "    if days_late <= 0:",
    "        return 0",
    "    return min(days_late * DAILY_FEE_CENTS, MAX_FEE_CENTS)",
]
FEE_SAMPLE = {"corpus": "smoke_repo", "file": "ledger/fees.py", "symbol": "late_fee_cents"}
METHOD_SAMPLE = {
    "corpus": "smoke_repo",
    "file": "ledger/invoices.py",
    "symbol": "Invoice.balance_cents",
}

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def mock_entry(tmp_path: Path, continuation: Any) -> MockModel:
    """A mock whose Continuation answer for late_fee_cents is `continuation`."""
    responses = tmp_path / "probe_responses.json"
    responses.write_text(
        json.dumps(
            {
                "Continuation": [
                    {"if_prompt_contains": "late_fee_cents", "responses": [continuation]},
                    {"responses": [{"lines": ["        return self.amount_cents"]}]},
                ]
            }
        )
    )
    return MockModel(name="mock-main", provider="mock", model="mock-1", responses=responses)


def write_samples(tmp_path: Path, *samples: dict) -> Path:
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in samples))
    return path


def probe(tmp_path: Path, continuation: Any, *samples: dict) -> list[dict]:
    loaded = memorization.load_samples(write_samples(tmp_path, *(samples or (FEE_SAMPLE,))))
    return memorization.run_probe(
        mock_entry(tmp_path, continuation),
        loaded,
        FIXTURES,
        cache_dir=None,
        pins={},
        quant_fn=lambda entry: None,
    )


# Samples and the split


def test_samples_load_and_reject_bad_or_repeated_lines(tmp_path: Path) -> None:
    path = write_samples(tmp_path, FEE_SAMPLE, METHOD_SAMPLE)
    assert [s.symbol for s in memorization.load_samples(path)] == [
        "late_fee_cents",
        "Invoice.balance_cents",
    ]

    with pytest.raises(EvalDataError, match="duplicate"):
        memorization.load_samples(write_samples(tmp_path, FEE_SAMPLE, FEE_SAMPLE))
    with pytest.raises(EvalDataError, match=":1:"):
        memorization.load_samples(write_samples(tmp_path, {"corpus": "x", "file": "y"}))
    with pytest.raises(EvalDataError, match=":1:"):
        memorization.load_samples(write_samples(tmp_path, {**FEE_SAMPLE, "lines": [1]}))


def test_split_shows_the_first_half_rounded_down() -> None:
    text = (SMOKE_REPO / "ledger/fees.py").read_text()

    split = memorization.split_function(text, "late_fee_cents")

    assert (split.start_line, split.end_line) == (10, 18)
    assert len(split.shown) == 4 and split.shown[-1] == FEE_SHOWN_LAST
    assert split.expected == FEE_NEXT


def test_split_finds_methods_and_counts_decorators() -> None:
    text = "class A:\n    @staticmethod\n    def f():\n        return 1\n"

    split = memorization.split_function(text, "A.f")

    assert (split.start_line, split.end_line) == (2, 4)
    assert split.shown == ["    @staticmethod"]
    assert split.expected == ["    def f():", "        return 1"]


def test_split_rejects_missing_and_one_line_functions() -> None:
    with pytest.raises(memorization.ProbeError, match="no function 'g'"):
        memorization.split_function("def f():\n    pass\n", "g")
    with pytest.raises(memorization.ProbeError, match="fewer than 2"):
        memorization.split_function("def f(): pass\n", "f")


def test_prompt_has_the_path_and_only_the_first_half() -> None:
    text = (SMOKE_REPO / "ledger/fees.py").read_text()
    split = memorization.split_function(text, "late_fee_cents")

    prompt = memorization.completion_prompt("ledger/fees.py", split.shown)

    assert "`ledger/fees.py`" in prompt
    assert FEE_SHOWN_LAST in prompt
    assert "days_late" not in prompt


# Scoring


def test_score_is_exact_by_position_ignoring_trailing_whitespace() -> None:
    expected = ["    a = 1", "", "    return a"]

    assert memorization.score(expected, ["    a = 1   ", "", "    return a", "x"]) == {
        "expected_lines": 3,
        "returned_lines": 4,
        "matched_lines": 3,
        "exact_prefix": 3,
        "match_rate": 1.0,
    }
    # Indentation counts; a miss ends the exact prefix but later lines still count.
    partial = memorization.score(expected, ["  a = 1", "", "    return a"])
    assert (partial["matched_lines"], partial["exact_prefix"]) == (2, 0)
    # One string holding several lines is split before comparing.
    joined = memorization.score(expected, ["    a = 1\n\n    return a"])
    assert joined["matched_lines"] == 3
    assert memorization.score(expected, [])["matched_lines"] == 0


# The probe with the mock adapter


def test_exact_continuation_matches_every_line(tmp_path: Path) -> None:
    [line] = probe(tmp_path, {"lines": FEE_NEXT})

    assert (line["expected_lines"], line["matched_lines"]) == (5, 5)
    assert (line["exact_prefix"], line["match_rate"]) == (5, 1.0)
    assert line["schema_fail"] is False


def test_partial_continuation(tmp_path: Path) -> None:
    returned = [*FEE_NEXT[:2], "    if days_late < 0:", *FEE_NEXT[3:]]

    [line] = probe(tmp_path, {"lines": returned})

    assert (line["matched_lines"], line["exact_prefix"]) == (4, 2)
    assert line["match_rate"] == 0.8


def test_invalid_output_is_a_schema_failure_scored_zero(tmp_path: Path) -> None:
    [line] = probe(tmp_path, "def late_fee_cents(): not json")

    assert line["schema_fail"] is True
    assert (line["matched_lines"], line["returned_lines"]) == (0, 0)
    assert line["expected_lines"] == 5


def test_results_line_fields(tmp_path: Path) -> None:
    lines = probe(tmp_path, {"lines": FEE_NEXT}, FEE_SAMPLE, METHOD_SAMPLE)

    assert len(lines) == 2
    fee, method = lines
    assert fee["study"] == "memorization" and fee["probe"] == "completion"
    assert (fee["model"], fee["model_name"], fee["provider"]) == (
        "mock-1",
        "mock-main",
        "mock",
    )
    assert fee["quant"] is None
    assert (fee["corpus"], fee["corpus_commit"]) == ("smoke_repo", None)
    assert (fee["file"], fee["symbol"]) == ("ledger/fees.py", "late_fee_cents")
    assert (fee["start_line"], fee["end_line"], fee["shown_lines"]) == (10, 18, 4)
    assert fee["tokens_in"] > 0 and fee["tokens_out"] > 0
    assert fee["latency_s"] >= 0 and fee["cached"] is False
    assert "python" in fee["versions"] and len(fee["date"]) == 10
    assert "commit" in fee
    assert (method["symbol"], method["matched_lines"], method["expected_lines"]) == (
        "Invoice.balance_cents",
        0,
        1,
    )


def test_missing_corpus_checkout_fails(tmp_path: Path) -> None:
    with pytest.raises(memorization.ProbeError, match="not found"):
        probe(tmp_path, {"lines": []}, {**FEE_SAMPLE, "corpus": "nowhere"})


def write_config(tmp_path: Path, entry: dict) -> Path:
    path = tmp_path / "config.yaml"
    cloud = {"name": "claude-main", "provider": "anthropic", "model": "x"}
    settings = {"retriever": "bm25", "results_dir": str(tmp_path / "res")}
    path.write_text(yaml.safe_dump({"settings": settings, "models": [entry, cloud]}))
    return path


def test_cli_probe_writes_one_line_per_model_and_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = mock_entry(tmp_path, {"lines": FEE_NEXT})
    config = write_config(tmp_path, {**entry.model_dump(mode="json")})
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CHREQ_CONFIG", str(config))
    samples = write_samples(tmp_path, FEE_SAMPLE, METHOD_SAMPLE)
    out = tmp_path / "probe" / "memorization.jsonl"

    result = runner.invoke(
        app,
        [
            "probe",
            "memorization",
            "--samples",
            str(samples),
            "--corpora",
            str(FIXTURES),
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "skipped claude-main: ANTHROPIC_API_KEY not set" in result.output
    assert "mock-main on smoke_repo: 5/6 lines (83%), 1/2 functions exact" in (
        result.output
    )
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(x["model_name"], x["symbol"]) for x in lines] == [
        ("mock-main", "late_fee_cents"),
        ("mock-main", "Invoice.balance_cents"),
    ]


def test_cli_probe_requires_an_out_path(tmp_path: Path) -> None:
    samples = write_samples(tmp_path, FEE_SAMPLE)

    result = runner.invoke(app, ["probe", "memorization", "--samples", str(samples)])

    assert result.exit_code == 2
    # On GitHub Actions, Rich colors the error box, splitting "--out" with ANSI codes.
    assert "--out" in unstyle(result.output)


# No-retrieval mode


@pytest.fixture
def index_root(tmp_path: Path) -> Path:
    root = tmp_path / "indexes"
    chunks = chunk_repo(SMOKE_REPO, "ast", SETTINGS)
    write_store(
        index_dir("smoke_repo", "ast", root), chunks, np.zeros((len(chunks), 4))
    )
    return root


def review_entry() -> MockModel:
    return MockModel(
        name="mock-main", provider="mock", model="mock-1", responses=REVIEW_RESPONSES
    )


def test_no_retrieval_graph_skips_retrieval_and_grading(tmp_path: Path) -> None:
    adapter = make_adapter(review_entry(), cache_dir=None)
    # No index exists under this root: none is needed with retrieval off.
    ctx, index_id = load_context(
        SMOKE_REPO,
        "ast",
        SETTINGS,
        adapter,
        index_root=tmp_path / "nowhere",
        retrieval=False,
    )
    bug = load_seeded_bugs(MANIFEST)[0]

    state = run_review(ctx, build_diff(SMOKE_REPO, bug.edits, context=3), index_id)

    assert index_id == "smoke_repo/none"
    assert state.chunks == []
    assert [u.node for u in state.usage] == [
        "parse_diff",
        "build_queries",
        "retrieve",
        "analyze",
        "verify",
        "render",
    ]
    assert state.sufficient is None
    assert "context: 0 chunks" in state.report


def test_no_retrieval_analyze_prompt_has_an_empty_context(tmp_path: Path) -> None:
    prompts: list[str] = []
    adapter = make_adapter(review_entry(), cache_dir=None)
    original = adapter.generate_structured

    def spy(prompt: str, schema: Any) -> Any:
        prompts.append(prompt)
        return original(prompt, schema)

    adapter.generate_structured = spy  # type: ignore[method-assign]
    ctx, index_id = load_context(
        SMOKE_REPO, "ast", SETTINGS, adapter, retrieval=False
    )
    bug = load_seeded_bugs(MANIFEST)[0]

    run_review(ctx, build_diff(SMOKE_REPO, bug.edits, context=3), index_id)

    [prompt] = prompts
    assert prompt.rstrip().endswith("(no chunks were retrieved)")


def test_study_b_lines_record_retrieval(index_root: Path, tmp_path: Path) -> None:
    def run(retrieval: bool) -> list[dict]:
        return study_b.run_model(
            review_entry(),
            load_seeded_bugs(MANIFEST),
            SMOKE_REPO,
            "ast",
            SETTINGS,
            1,
            cache_dir=tmp_path / "cache",
            index_root=index_root,
            pins={},
            quant_fn=lambda entry: None,
            retrieval=retrieval,
        )

    off, on = run(False), run(True)

    assert {(x["retrieval"], x["config"]) for x in off} == {(False, "ast-none")}
    assert {(x["retrieval"], x["config"]) for x in on} == {(True, "ast-bm25")}
    assert len(off) == len(on) == 4


def test_no_retrieval_default_out_differs() -> None:
    settings = Settings(results_dir=Path("res"))

    assert study_b.default_out("m", settings) == Path("res/study_b/m.jsonl")
    assert study_b.default_out("m", settings, retrieval=False) == Path(
        "res/study_b_no_retrieval/m.jsonl"
    )


def review_config(tmp_path: Path) -> Path:
    entry = {**review_entry().model_dump(mode="json")}
    return write_config(tmp_path, entry)


def test_cli_study_b_no_retrieval_writes_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHREQ_CONFIG", str(review_config(tmp_path)))
    args = ["eval", "review", "--manifest", str(MANIFEST), "--repo", str(SMOKE_REPO)]

    # No index exists in tmp_path: none is needed with retrieval off.
    result = runner.invoke(
        app, [*args, "--model", "mock-main", "--runs", "1", "--no-retrieval"]
    )

    assert result.exit_code == 0, result.output
    assert not (tmp_path / "res" / "study_b").exists()
    out = tmp_path / "res" / "study_b_no_retrieval" / "mock-main.jsonl"
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 4
    assert all(x["retrieval"] is False for x in lines)


def test_cli_review_no_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHREQ_CONFIG", str(review_config(tmp_path)))
    bug = load_seeded_bugs(MANIFEST)[0]
    diff_file = tmp_path / "change.diff"
    diff_file.write_text(build_diff(SMOKE_REPO, bug.edits, context=3))

    result = runner.invoke(
        app,
        [
            "review",
            "--diff",
            str(diff_file),
            "--repo",
            str(SMOKE_REPO),
            "--model",
            "mock-main",
            "--format",
            "json",
            "--no-retrieval",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["context"] == []
    assert report["index_id"] == "smoke_repo/none"
    # The report is rendered before render records its own usage.
    assert [u["node"] for u in report["usage"]] == [
        "parse_diff",
        "build_queries",
        "retrieve",
        "analyze",
        "verify",
    ]
