import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.config import Settings
from changesrequested.evals import study_a
from changesrequested.evals.cases import LineRange, load_retrieval_cases
from changesrequested.evals.study_a import (
    CONFIGS,
    K,
    overlaps,
    read_pins,
    run_config,
    score_case,
    summarize,
)
from changesrequested.indexing import build
from changesrequested.indexing.store import Chunk

FIXTURES = Path(__file__).parent / "fixtures"
REPO = FIXTURES / "eval_repo"
CASES = FIXTURES / "eval_data" / "cases_valid.jsonl"
SETTINGS = Settings(embedding_model="fake/model")
VOCAB = ["reorder", "quantity", "price", "discount", "item", "remove", "add"]

CONFIG = """
settings:
  embedding_model: fake/model
models:
  - name: local
    provider: ollama
    model: m
    endpoint: http://localhost:1/v1
"""

runner = CliRunner()


def fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    """Counts of VOCAB words plus one, so no vector is zero. No model."""
    return np.array(
        [[text.lower().count(word) + 1 for word in VOCAB] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture(autouse=True)
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "embed", fake_embed)
    monkeypatch.setattr(study_a, "embed", fake_embed)


def chunk(file: str, start: int, end: int, text: str = "x" * 40) -> Chunk:
    return Chunk(file, None, start, end, text)


def rel(file: str, start: int, end: int) -> LineRange:
    return LineRange(file=file, lines=(start, end))


# The overlap-based hit rule.


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (10, 20, True),  # same range
        (1, 10, True),  # touches the first relevant line
        (20, 30, True),  # touches the last relevant line
        (12, 14, True),  # inside
        (1, 40, True),  # contains
        (1, 9, False),  # ends just before
        (21, 30, False),  # starts just after
    ],
)
def test_overlap_is_inclusive_line_intersection(
    start: int, end: int, expected: bool
) -> None:
    assert overlaps(chunk("a.py", start, end), rel("a.py", 10, 20)) is expected


def test_overlap_needs_the_same_file() -> None:
    assert not overlaps(chunk("b.py", 10, 20), rel("a.py", 10, 20))
    assert not overlaps(chunk("pkg/a.py", 10, 20), rel("a.py", 10, 20))


def test_score_case_ranks_and_recall() -> None:
    relevant = [rel("a.py", 10, 20), rel("b.py", 1, 5)]
    retrieved = [chunk("c.py", 1, 99)] * 5 + [
        chunk("a.py", 15, 30),
        chunk("a.py", 18, 19),
        chunk("c.py", 1, 2),
        chunk("b.py", 1, 5),  # rank 9: beyond K, ignored
    ]
    scores = score_case(retrieved, relevant)

    assert scores["hit_at_5"] is False
    assert scores["hit_at_8"] is True
    assert scores["first_hit_rank"] == 6
    assert scores["rr"] == pytest.approx(1 / 6)
    assert scores["relevant_found"] == 1
    assert scores["relevant_total"] == 2
    assert scores["recall_at_8"] == 0.5
    assert scores["tokens"] == 8 * 40 // 4


def test_score_case_first_rank_hit() -> None:
    relevant = [rel("a.py", 10, 20)]
    scores = score_case([chunk("a.py", 1, 10)], relevant)

    assert scores["hit_at_5"] and scores["hit_at_8"]
    assert scores["rr"] == 1.0
    assert scores["recall_at_8"] == 1.0


def test_score_case_no_hit_scores_zero() -> None:
    scores = score_case([chunk("a.py", 1, 9)], [rel("a.py", 10, 20)])

    assert scores["first_hit_rank"] is None
    assert scores["rr"] == 0.0
    assert not scores["hit_at_5"] and not scores["hit_at_8"]
    assert scores["recall_at_8"] == 0.0


def test_score_case_counts_each_relevant_entry_once() -> None:
    relevant = [rel("a.py", 10, 20), rel("a.py", 30, 40)]
    retrieved = [chunk("a.py", 12, 13), chunk("a.py", 14, 15)]

    assert score_case(retrieved, relevant)["recall_at_8"] == 0.5


def test_configs_match_the_spec() -> None:
    assert {name: (c.chunker, c.retriever) for name, c in CONFIGS.items()} == {
        "A1": ("naive", "vector"),
        "A2": ("ast", "vector"),
        "A3": ("ast", "bm25"),
        "A4": ("ast", "hybrid"),
        "A5": ("ast", "hybrid_rerank"),
        "A6": ("naive", "hybrid"),
    }


# The runner on fixture cases.


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A4", "A6"])
def test_run_config_writes_one_line_per_case(name: str) -> None:
    cases = load_retrieval_cases(CASES)
    lines = run_config(name, cases, REPO, SETTINGS, fake_embed, pins={})

    assert [line["case"] for line in lines] == [case.id for case in cases]
    for line, case in zip(lines, cases, strict=True):
        assert line["study"] == "A"
        assert line["config"] == name
        assert (line["chunker"], line["retriever"]) == (
            CONFIGS[name].chunker,
            CONFIGS[name].retriever,
        )
        assert (line["kind"], line["split"]) == (case.kind, case.split)
        assert line["k"] == K
        assert line["embedding_model"] == "fake/model"
        assert line["corpus"] == "eval_repo"
        assert line["corpus_commit"] is None
        assert line["rerank_model"] is None
        assert set(line["versions"]) == {"python", *study_a.PINNED_PACKAGES}
        assert line["index_build_s"] >= 0 and line["latency_s"] >= 0
        assert 0 < len(line["retrieved"]) <= K
        assert line["recall_at_8"] == line["relevant_found"] / line["relevant_total"]
        json.dumps(line)


def test_run_config_scores_retrieved_chunks() -> None:
    cases = load_retrieval_cases(FIXTURES / "eval_data" / "study_a_cases.jsonl")
    hit, miss = run_config("A3", cases, REPO, SETTINGS, fake_embed, pins={})

    assert hit["retrieved"][0]["symbol"] == "Inventory.needs_reorder"
    assert hit["first_hit_rank"] == 1
    assert hit["hit_at_5"] and hit["hit_at_8"] and hit["rr"] == 1.0
    assert hit["recall_at_8"] == 1.0

    # BM25 returns only chunks that share a token: pricing.py, never Item.
    assert {r["file"] for r in miss["retrieved"]} == {"shelf/pricing.py"}
    assert miss["first_hit_rank"] is None
    assert not miss["hit_at_8"] and miss["rr"] == 0.0 and miss["recall_at_8"] == 0.0


def test_run_config_warms_up_the_retriever_before_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries: list[str] = []

    class Recording:
        def retrieve(self, query: str, k: int) -> list:
            queries.append(query)
            return []

    monkeypatch.setattr(study_a, "make_retriever", lambda *args: Recording())
    cases = load_retrieval_cases(CASES)
    run_config("A3", cases, REPO, SETTINGS, fake_embed, pins={})

    assert queries[0] == study_a.WARM_UP_QUERY
    assert len(queries) == len(cases) + 1


def test_run_config_rejects_unknown_config() -> None:
    with pytest.raises(ValueError, match="unknown config 'A9'"):
        run_config("A9", [], REPO, SETTINGS, fake_embed, pins={})


def test_corpus_commit_comes_from_the_pin_list(tmp_path: Path) -> None:
    script = tmp_path / "fetch.sh"
    script.write_text(
        'CORPORA=(\n  "eval_repo https://example.com/x.git abc123"\n)\n'
        'for entry in "${CORPORA[@]}"; do\n'
    )
    pins = read_pins(script)
    assert pins == {"eval_repo": "abc123"}

    cases = load_retrieval_cases(CASES)[:1]
    [line] = run_config("A3", cases, REPO, SETTINGS, fake_embed, pins=pins)
    assert line["corpus_commit"] == "abc123"


def test_summary_shows_counts_per_split() -> None:
    lines = run_config(
        "A3", load_retrieval_cases(CASES), REPO, SETTINGS, fake_embed, pins={}
    )
    text = summarize(lines)

    heldout = next(row for row in text.splitlines() if row.startswith("heldout"))
    tuning = next(row for row in text.splitlines() if row.startswith("tuning"))
    assert "/2 " in heldout and "/2 " in tuning


# The CLI.


def test_cli_eval_retrieval_writes_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out" / "a1.jsonl"

    result = runner.invoke(
        app,
        [
            "eval", "retrieval", "--config", "A1",
            "--cases", str(CASES), "--repo", str(REPO), "--out", str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["case"] for line in lines] == ["c01", "c02", "c03", "c04"]
    assert {line["config"] for line in lines} == {"A1"}
    assert "heldout" in result.output and "tuning" in result.output
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "indexes").exists()


def test_cli_default_out_is_under_results_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["eval", "retrieval", "--config", "A3", "--cases", str(CASES),
         "--repo", str(REPO)],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "results" / "study_a" / "A3.jsonl").is_file()


def test_cli_unknown_config_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text(CONFIG)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["eval", "retrieval", "--config", "A9", "--cases", str(CASES),
         "--repo", str(REPO), "--out", str(tmp_path / "x.jsonl")],
    )

    assert result.exit_code == 1
    assert "unknown config 'A9'" in result.output
    assert not (tmp_path / "x.jsonl").exists()
