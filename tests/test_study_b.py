import json
import socket
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from changesrequested.agent.schemas import Finding
from changesrequested.cli import app
from changesrequested.config import CloudModel, LocalModel, MockModel, Settings
from changesrequested.evals import study_b
from changesrequested.evals.cases import Edit, LineRange, SeededBug, load_seeded_bugs
from changesrequested.evals.validate import validate_bugs_file
from changesrequested.indexing.build import chunk_repo, index_dir
from changesrequested.indexing.store import write_store
from changesrequested.models.cache import ResponseCache
from changesrequested.models.factory import make_adapter
from changesrequested.models.mock import MockAdapter

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_REPO = FIXTURES / "smoke_repo"
DATA = FIXTURES / "review_eval"
MANIFEST = DATA / "manifest.jsonl"
RESPONSES = DATA / "mock_responses.json"
SETTINGS = Settings(retriever="bm25")
ENTRY = MockModel(name="mock-main", provider="mock", model="mock-1", responses=RESPONSES)

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def index_root(tmp_path: Path) -> Path:
    """The smoke repo's AST index with zero vectors (BM25 needs none)."""
    root = tmp_path / "indexes"
    chunks = chunk_repo(SMOKE_REPO, "ast", SETTINGS)
    write_store(
        index_dir("smoke_repo", "ast", root), chunks, np.zeros((len(chunks), 4))
    )
    return root


def bug(
    lines: tuple[int, int] = (20, 25),
    edits: list[Edit] | None = None,
    file: str = "ledger/invoices.py",
) -> SeededBug:
    return SeededBug(
        id="b01",
        edits=edits or [Edit(file=file, line=lines[0], old=["a"], new=["b"])],
        bug_type="broken-contract",
        location=LineRange(file=file, lines=lines),
        needs_context=False,
        description="hidden",
    )


def finding(line: int, file: str = "ledger/invoices.py") -> Finding:
    return Finding(
        file=file,
        line=line,
        severity="high",
        claim="wrong",
        evidence_chunk_ids=[],
        suggested_test="t",
    )


def run(index_root: Path, tmp_path: Path, runs: int = 1, **kwargs: Any) -> list[dict]:
    return study_b.run_model(
        ENTRY,
        load_seeded_bugs(MANIFEST),
        SMOKE_REPO,
        "ast",
        SETTINGS,
        runs,
        cache_dir=tmp_path / "cache",
        index_root=index_root,
        pins={},
        **kwargs,
    )


def by_case(lines: list[dict], run_index: int = 1) -> dict[str, dict]:
    return {x["case"]: x for x in lines if x["run"] == run_index}


# The fixture manifest


def test_fixture_manifest_is_valid_against_the_smoke_repo() -> None:
    report = validate_bugs_file(MANIFEST, SMOKE_REPO)

    assert report.failures == []
    assert report.parsed == 4


# The catch rule


@pytest.mark.parametrize(
    ("line", "caught"),
    [(17, True), (16, False), (20, True), (25, True), (28, True), (29, False)],
)
def test_catch_is_within_three_lines_of_the_range(line: int, caught: bool) -> None:
    assert study_b.is_catch(finding(line), bug((20, 25))) is caught


def test_finding_in_another_file_is_not_a_catch() -> None:
    assert not study_b.is_catch(finding(22, file="ledger/fees.py"), bug((20, 25)))


def test_clean_diff_has_nothing_to_catch() -> None:
    clean = SeededBug(
        id="c01",
        edits=[Edit(file="ledger/fees.py", line=1, old=["a"], new=["b"])],
        bug_type=None,
        location=None,
        needs_context=False,
        description="harmless",
    )
    assert not study_b.is_catch(finding(1, file="ledger/fees.py"), clean)


def test_range_moves_with_lines_inserted_above_it() -> None:
    edits = [
        Edit(file="a.py", line=5, old=[], new=["x", "y"]),  # 2 lines above
        Edit(file="a.py", line=21, old=["p"], new=["q", "r", "s"]),  # +2 inside
        Edit(file="b.py", line=1, old=[], new=["z"]),  # other file: no shift
    ]
    location = LineRange(file="a.py", lines=(20, 25))

    assert study_b.changed_range(location, edits) == (22, 29)


def test_range_of_a_deletion_never_inverts() -> None:
    edits = [Edit(file="a.py", line=20, old=["a", "b", "c"], new=[])]

    assert study_b.changed_range(LineRange(file="a.py", lines=(20, 22)), edits) == (
        20,
        20,
    )


# The runner: hit, miss, false alarm, clean


def test_hit_miss_and_false_alarm(index_root: Path, tmp_path: Path) -> None:
    lines = by_case(run(index_root, tmp_path))
    hit, miss, false_alarm, quiet = (lines[c] for c in ("e01", "e02", "e03", "e04"))

    assert hit["caught"] is True
    assert hit["needs_context"] is True
    assert [f["line"] for f in hit["matched_findings"]] == [25]
    assert hit["unmatched_findings"] == []

    # The only finding near the bug cites a chunk that does not exist, so the
    # verifier drops it: catches count verified findings only.
    assert miss["caught"] is False
    assert (miss["findings"], miss["dropped"]) == (0, 1)
    assert miss["citations"]["evidence_checked"] == 1
    assert miss["citations"]["evidence_valid"] == 0

    assert false_alarm["is_clean"] is True
    assert false_alarm["caught"] is None
    [alarm] = false_alarm["unmatched_findings"]
    assert (alarm["file"], alarm["line"], alarm["severity"]) == (
        "ledger/invoices.py",
        17,
        "low",
    )
    assert alarm["id"] == study_b.finding_id(
        "mock-main",
        "e03",
        Finding(
            file="ledger/invoices.py",
            line=17,
            severity="low",
            claim=alarm["claim"],
            evidence_chunk_ids=[],
            suggested_test="",
        ),
    )

    assert quiet["caught"] is None
    assert (quiet["findings"], quiet["unmatched_findings"]) == (0, [])


def test_results_line_fields(index_root: Path, tmp_path: Path) -> None:
    line = by_case(run(index_root, tmp_path))["e01"]

    assert {k: line[k] for k in ("study", "config", "model", "model_name")} == {
        "study": "B",
        "config": "ast-bm25",
        "model": "mock-1",
        "model_name": "mock-main",
    }
    assert line["provider"] == "mock"
    assert line["quant"] is None
    assert (line["corpus"], line["corpus_commit"]) == ("smoke_repo", None)
    assert line["completed"] is True
    assert (line["schema_fail"], line["repaired"], line["fallback"]) == (
        False,
        False,
        False,
    )
    assert line["tokens_in"] > 0 and line["tokens_out"] > 0
    assert line["cost_usd"] == 0.0
    assert line["cached"] is False
    assert "python" in line["versions"]
    assert json.loads(json.dumps(line)) == line


def test_description_never_reaches_a_prompt(
    index_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts: list[str] = []
    original = MockAdapter.generate_structured

    def record(self: MockAdapter, prompt: str, schema: Any) -> Any:
        prompts.append(prompt)
        return original(self, prompt, schema)

    monkeypatch.setattr(MockAdapter, "generate_structured", record)
    run(index_root, tmp_path)

    assert prompts
    for prompt in prompts:
        assert "SECRET-" not in prompt
        for item in load_seeded_bugs(MANIFEST):
            assert item.description not in prompt


def test_quant_is_recorded(index_root: Path, tmp_path: Path) -> None:
    lines = run(index_root, tmp_path, quant_fn=lambda entry: "Q4_K_M")

    assert {x["quant"] for x in lines} == {"Q4_K_M"}


# Runs and the response cache


def test_run_index_changes_the_cache_key() -> None:
    from changesrequested.agent.schemas import Analysis

    run_1 = ResponseCache.key("p", Analysis, ENTRY, "run-1")
    run_2 = ResponseCache.key("p", Analysis, ENTRY, "run-2")

    assert run_1 != run_2
    assert run_1 == ResponseCache.key("p", Analysis, ENTRY, "run-1")
    assert ResponseCache.key("p", Analysis, ENTRY) not in (run_1, run_2)


def test_prices_do_not_change_the_cache_key() -> None:
    from changesrequested.agent.schemas import Analysis

    entry = CloudModel(name="c", provider="anthropic", model="m")
    priced = entry.model_copy(
        update={"price_in_per_mtok": 3.0, "price_out_per_mtok": 15.0}
    )

    assert ResponseCache.key("p", Analysis, entry) == ResponseCache.key(
        "p", Analysis, priced
    )


def test_each_run_is_a_separate_call_and_reruns_hit_the_cache(
    index_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    original = MockAdapter._complete

    def count(self: MockAdapter, prompt: str, schema: Any) -> Any:
        calls.append(schema.__name__)
        return original(self, prompt, schema)

    monkeypatch.setattr(MockAdapter, "_complete", count)

    first = run(index_root, tmp_path, runs=2)
    per_run = len(calls) // 2
    assert per_run > 0 and len(calls) == 2 * per_run  # run 2 did not hit run 1
    assert not any(x["cached"] for x in first)

    calls.clear()
    again = run(index_root, tmp_path, runs=2)
    assert calls == []  # identical rerun of runs 1 and 2: all cache hits
    assert all(x["cached"] for x in again)
    strip = ("cached", "latency_s")  # latency adds local nodes' wall time
    assert [{k: v for k, v in x.items() if k not in strip} for x in again] == [
        {k: v for k, v in x.items() if k not in strip} for x in first
    ]


def test_make_adapter_salts_its_cache(tmp_path: Path) -> None:
    adapter = make_adapter(ENTRY, cache_dir=tmp_path, cache_salt="run-2")

    assert adapter.cache is not None and adapter.cache.salt == "run-2"  # type: ignore[attr-defined]


# Cost and quantization


def test_cost_from_prices() -> None:
    priced = CloudModel(
        name="c",
        provider="anthropic",
        model="m",
        price_in_per_mtok=3.0,
        price_out_per_mtok=15.0,
    )
    unpriced = CloudModel(name="g", provider="google", model="m")
    local = LocalModel(name="l", provider="ollama", model="m", endpoint="http://x/v1")

    assert study_b.cost_usd(priced, 1_000_000, 100_000) == 4.5
    assert study_b.cost_usd(unpriced, 10, 10) is None
    assert study_b.cost_usd(local, 10, 10) == 0.0
    assert study_b.cost_usd(ENTRY, 10, 10) == 0.0


def test_ollama_quant_reads_api_show(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"details": {"quantization_level": "Q4_K_M"}}'

    def fake_urlopen(request: Any, timeout: float) -> Response:
        seen.append(request.full_url)
        return Response()

    monkeypatch.setattr(study_b.urllib.request, "urlopen", fake_urlopen)
    entry = LocalModel(
        name="l", provider="ollama", model="qwen", endpoint="http://host:11434/v1"
    )

    assert study_b.ollama_quant(entry) == "Q4_K_M"
    assert seen == ["http://host:11434/api/show"]
    assert study_b.ollama_quant(ENTRY) is None
    vllm = LocalModel(name="v", provider="vllm", model="q", endpoint="http://h/v1")
    assert study_b.ollama_quant(vllm) is None


def test_ollama_quant_is_none_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(request: Any, timeout: float) -> None:
        raise study_b.urllib.error.URLError("refused")

    monkeypatch.setattr(study_b.urllib.request, "urlopen", fail)
    entry = LocalModel(name="l", provider="ollama", model="q", endpoint="http://h/v1")

    assert study_b.ollama_quant(entry) is None


# Metrics


def line(
    case: str,
    run_index: int,
    caught: bool | None,
    *,
    needs_context: bool = False,
    findings: int = 1,
    unmatched: int = 0,
    schema_fail: bool = False,
    repaired: bool = False,
    completed: bool = True,
    latency: float = 1.0,
    cost: float | None = 0.01,
) -> dict:
    return {
        "model_name": "m",
        "case": case,
        "run": run_index,
        "is_clean": caught is None,
        "needs_context": needs_context,
        "caught": caught,
        "findings": findings,
        "unmatched_findings": [{"id": str(i)} for i in range(unmatched)],
        "citations": {
            "findings": findings,
            "files_checked": 1,
            "files_valid": 1,
            "lines_checked": 1,
            "lines_valid": 1,
            "evidence_checked": 2,
            "evidence_valid": 1,
        },
        "schema_fail": schema_fail,
        "repaired": repaired,
        "completed": completed,
        "tokens_in": 1000,
        "tokens_out": 100,
        "latency_s": latency,
        "cost_usd": cost,
    }


HAND_MADE = [
    # run 1: b1 caught, b2 (needs context) missed, clean c1 raises an alarm
    line("b1", 1, True, latency=1.0),
    line("b2", 1, False, needs_context=True, unmatched=1, latency=2.0),
    line("c1", 1, None, unmatched=1, latency=3.0),
    # run 2: both bugs caught, c1 quiet; b2's first output failed and was repaired
    line("b1", 2, True, latency=4.0),
    line("b2", 2, True, needs_context=True, schema_fail=True, repaired=True, latency=5.0),
    line("c1", 2, None, findings=0, latency=6.0),
    # run 3: b1 missed after a failed repair (fallback, so not completed)
    line("b1", 3, False, findings=0, schema_fail=True, completed=False, latency=7.0),
    line("b2", 3, True, needs_context=True, latency=8.0),
    line("c1", 3, None, findings=0, latency=9.0),
]


def test_metrics_on_hand_made_lines() -> None:
    m = study_b.study_b_metrics(HAND_MADE)

    assert (m["reviews"], m["runs"]) == (9, 3)
    assert m["catch"] == {"n": 4, "total": 6, "rate": 4 / 6, "cases": 2, "per_run": [1, 2, 1]}
    assert m["context_catch"] == {
        "n": 2,
        "total": 3,
        "rate": 2 / 3,
        "cases": 1,
        "per_run": [0, 1, 1],
    }
    assert m["findings"] == 6
    assert m["unmatched_findings"] == 2
    assert m["clean_reviews_with_findings"] == {"n": 1, "total": 3, "rate": 1 / 3}
    # Each line checks 1 file, 1 line and 2 evidence ids, 3 of 4 valid.
    assert m["citation_validity"] == {"n": 27, "total": 36, "rate": 0.75}
    assert m["schema_fail"] == {"n": 2, "total": 9, "rate": 2 / 9}
    assert m["repaired"] == {"n": 1, "total": 2, "rate": 0.5}
    assert m["completed"] == {"n": 8, "total": 9, "rate": 8 / 9}
    assert m["latency_p50_s"] == 5.0
    assert m["latency_p95_s"] == pytest.approx(8.6)
    assert (m["tokens_in_mean"], m["tokens_out_mean"]) == (1000, 100)
    assert m["cost_usd_mean"] == pytest.approx(0.01)
    assert m["cost_usd_total"] == pytest.approx(0.09)


def test_cost_is_unknown_if_any_review_is_unpriced() -> None:
    lines = [*HAND_MADE[:2], line("b3", 1, True, cost=None)]
    m = study_b.study_b_metrics(lines)

    assert (m["cost_usd_mean"], m["cost_usd_total"]) == (None, None)


def test_summary_shows_counts_next_to_percentages() -> None:
    text = study_b.summarize(HAND_MADE)

    assert "bug catch rate       4/6 (67%)  per run [1, 2, 1]" in text
    assert "context-dependent    2/3 (67%)" in text
    assert "graph completion     8/9 (89%)" in text


# CLI


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    entry = {
        "name": "mock-main",
        "provider": "mock",
        "model": "mock-1",
        "responses": str(RESPONSES),
    }
    cloud = {"name": "claude-main", "provider": "anthropic", "model": "x"}
    path.write_text(
        yaml.safe_dump(
            {
                "settings": {"retriever": "bm25", "results_dir": str(tmp_path / "res")},
                "models": [entry, cloud],
            }
        )
    )
    return path


def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str):
    monkeypatch.chdir(tmp_path)  # index lookup and response cache are relative
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CHREQ_CONFIG", str(write_config(tmp_path)))
    args = ["eval", "review", "--manifest", str(MANIFEST), "--repo", str(SMOKE_REPO)]
    return runner.invoke(app, [*args, *extra])


def test_cli_runs_every_available_model_and_reports_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    result = cli(tmp_path, monkeypatch, "--runs", "2")

    assert result.exit_code == 0, result.output
    assert "skipped claude-main: ANTHROPIC_API_KEY not set" in result.output
    assert "bug catch rate       2/4 (50%)  per run [1, 1]" in result.output
    out = tmp_path / "res" / "study_b" / "mock-main.jsonl"
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 8
    assert {x["run"] for x in lines} == {1, 2}


def test_cli_one_model_to_an_out_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    out = tmp_path / "b.jsonl"
    result = cli(
        tmp_path, monkeypatch, "--model", "mock-main", "--runs", "1", "--out", str(out)
    )

    assert result.exit_code == 0, result.output
    assert "skipped" not in result.output
    assert len(out.read_text().splitlines()) == 4


def test_cli_needs_the_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = cli(tmp_path, monkeypatch, "--chunker", "naive")

    assert result.exit_code == 1
    assert "chreq index" in result.output


def test_cli_unavailable_model_names_the_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_root: Path
) -> None:
    result = cli(tmp_path, monkeypatch, "--model", "claude-main")

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY" in result.output
