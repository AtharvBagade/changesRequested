"""End-to-end smoke test: index, review and the review eval on the mock model.

It runs the real CLI in process on the smoke fixture (one seeded bug, one clean
diff) with no network and no API keys, so CI can run it on every PR. Only the
embedding model is faked: BM25 retrieval never reads the vectors, and loading
the real model would download it.
"""

import json
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.evals.cases import load_seeded_bugs
from changesrequested.evals.edits import build_diff
from changesrequested.evals.study_b import DIFF_CONTEXT, study_b_metrics
from changesrequested.indexing import build

pytestmark = pytest.mark.smoke

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_REPO = FIXTURES / "smoke_repo"
SMOKE_DATA = FIXTURES / "smoke_data"
MANIFEST = SMOKE_DATA / "manifest.jsonl"
RESPONSES = SMOKE_DATA / "mock_responses.json"

runner = CliRunner()


def fake_embed(texts: list[str], settings: Any) -> np.ndarray:
    """Deterministic unit vectors, so indexing never loads a real model."""
    vectors = np.ones((len(texts), 4), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory with a mock-only config, no keys and no network."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the smoke test must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(build, "embed", fake_embed)

    config = {
        "settings": {"retriever": "bm25", "results_dir": str(tmp_path / "results")},
        "models": [
            {
                "name": "mock-main",
                "provider": "mock",
                "model": "mock-1",
                "responses": str(RESPONSES),
            }
        ],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("CHREQ_CONFIG", str(path))
    # Indexes and the response cache are written relative to the working dir.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def invoke(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_index_review_and_eval_end_to_end(workdir: Path) -> None:
    # 1. chreq index
    out = invoke("index", str(SMOKE_REPO), "--chunker", "ast")
    assert "indexed" in out
    assert (workdir / "indexes" / "smoke_repo" / "ast").is_dir()

    # 2. chreq review on the seeded bug, with the diff the eval builds
    bug = next(b for b in load_seeded_bugs(MANIFEST) if b.id == "s01")
    diff = workdir / "s01.diff"
    diff.write_text(build_diff(SMOKE_REPO, bug.edits, context=DIFF_CONTEXT))
    report = invoke(
        "review", "--diff", str(diff), "--repo", str(SMOKE_REPO), "--model", "mock-main"
    )
    assert "## Findings (1)" in report
    assert "ledger/invoices.py:25 (high)" in report

    # 3. the review eval on both cases
    results = workdir / "smoke.jsonl"
    invoke(
        "eval",
        "review",
        "--model",
        "mock-main",
        "--manifest",
        str(MANIFEST),
        "--repo",
        str(SMOKE_REPO),
        "--runs",
        "1",
        "--out",
        str(results),
    )
    lines = [json.loads(x) for x in results.read_text().splitlines()]
    cases = {x["case"]: x for x in lines}
    assert sorted(cases) == ["s01", "s02"]

    caught, clean = cases["s01"], cases["s02"]
    assert caught["caught"] is True
    assert [f["line"] for f in caught["matched_findings"]] == [25]
    assert caught["citations"]["evidence_checked"] > 0
    assert clean["is_clean"] is True
    assert clean["caught"] is None
    assert clean["findings"] == 0  # no false alarm
    assert clean["unmatched_findings"] == []

    for line in lines:
        assert line["completed"] is True
        assert line["schema_fail"] is False
        c = line["citations"]
        assert c["files_valid"] == c["files_checked"]
        assert c["lines_valid"] == c["lines_checked"]
        assert c["evidence_valid"] == c["evidence_checked"]

    metrics = study_b_metrics(lines)
    assert (metrics["catch"]["n"], metrics["catch"]["total"]) == (1, 1)
    assert (metrics["context_catch"]["n"], metrics["context_catch"]["total"]) == (1, 1)
    assert metrics["clean_reviews_with_findings"]["n"] == 0
