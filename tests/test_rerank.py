import sys
import time
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from changesrequested.config import ConfigError, Settings, read_config
from changesrequested.indexing.build import chunk_repo
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval import rerank as rerank_module
from changesrequested.retrieval.base import ScoredChunk
from changesrequested.retrieval.factory import make_retriever, retriever_name
from changesrequested.retrieval.hybrid import HybridRetriever
from changesrequested.retrieval.rerank import RERANK_DEPTH, RerankRetriever

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "retrieval_repo"
SETTINGS = Settings(naive_chunk_lines=100, naive_chunk_overlap=0)
MODELS = (
    "models:\n  - name: m\n    provider: ollama\n    model: x\n"
    "    endpoint: http://localhost:1\n"
)


@pytest.fixture
def chunks() -> list[Chunk]:
    return chunk_repo(FIXTURE_REPO, "naive", SETTINGS)


class FixedRanking:
    """A first stage returning fixed chunk ids, best first."""

    def __init__(self, chunks: list[Chunk], ids: list[int]) -> None:
        self.hits = [ScoredChunk(i, chunks[i], float(-n)) for n, i in enumerate(ids)]
        self.asked: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked.append(k)
        return self.hits[:k]


def score_by(chunks: list[Chunk], scores: list[float], delay: float = 0.0):
    """A fake cross-encoder: chunk i scores scores[i]. Records batch sizes."""
    table = {c.text: s for c, s in zip(chunks, scores, strict=True)}
    calls: list[int] = []

    def score_fn(query: str, texts: list[str], settings: Settings) -> np.ndarray:
        calls.append(len(texts))
        time.sleep(delay)
        return np.array([table[t] for t in texts])

    score_fn.calls = calls  # type: ignore[attr-defined]
    return score_fn


def fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    return np.array([[t.count("cart"), t.count("user"), 1.0] for t in texts])


def test_reranks_by_cross_encoder_score(chunks: list[Chunk]) -> None:
    # The first stage ranks chunks in index order; the cross-encoder prefers
    # the last one.
    scores = [float(n) for n in range(len(chunks))]
    reranker = RerankRetriever(
        FixedRanking(chunks, list(range(len(chunks)))),
        SETTINGS,
        score_by(chunks, scores),
    )
    hits = reranker.retrieve("q", 2)
    assert [h.chunk_id for h in hits] == [len(chunks) - 1, len(chunks) - 2]
    assert hits[0].score == float(len(chunks) - 1)


def test_ties_break_on_lower_chunk_id(chunks: list[Chunk]) -> None:
    ids = list(reversed(range(len(chunks))))
    tied = score_by(chunks, [1.0] * len(chunks))
    hits = RerankRetriever(FixedRanking(chunks, ids), SETTINGS, tied).retrieve("q", 3)
    assert [h.chunk_id for h in hits] == [0, 1, 2]


def test_reranks_candidates_deeper_than_k(chunks: list[Chunk]) -> None:
    first = FixedRanking(chunks, [0, 1, 2])
    score_fn = score_by(chunks, [0.0] * len(chunks))
    RerankRetriever(first, SETTINGS, score_fn).retrieve("q", 1)
    assert first.asked == [RERANK_DEPTH]
    assert score_fn.calls == [3]


def test_records_rerank_latency(chunks: list[Chunk]) -> None:
    slow = score_by(chunks, [0.0] * len(chunks), delay=0.02)
    reranker = RerankRetriever(FixedRanking(chunks, [0, 1]), SETTINGS, slow)
    assert reranker.last_rerank_seconds is None
    reranker.retrieve("q", 2)
    assert reranker.last_rerank_seconds is not None
    assert reranker.last_rerank_seconds >= 0.02
    reranker.retrieve("", 2)
    assert reranker.last_rerank_seconds == 0.0


def test_rerank_edge_cases(chunks: list[Chunk]) -> None:
    def never(query: str, texts: list[str], settings: Settings) -> np.ndarray:
        raise AssertionError("nothing to rerank")

    reranker = RerankRetriever(FixedRanking(chunks, [0]), SETTINGS, never)
    assert reranker.retrieve("q", 0) == []
    assert reranker.retrieve("  ", 5) == []
    assert (
        RerankRetriever(FixedRanking(chunks, []), SETTINGS, never).retrieve("q", 5)
        == []
    )
    with pytest.raises(ValueError, match="k must not be negative"):
        reranker.retrieve("q", -1)


def test_factory_builds_hybrid_rerank(chunks: list[Chunk]) -> None:
    vectors = fake_embed([c.text for c in chunks], SETTINGS)
    score_fn = score_by(chunks, [float(n) for n in range(len(chunks))])
    retriever = make_retriever(
        "hybrid_rerank", chunks, vectors, SETTINGS, fake_embed, score_fn
    )
    assert isinstance(retriever, RerankRetriever)
    assert isinstance(retriever.first, HybridRetriever)
    hits = retriever.retrieve("cart user", 1)
    assert hits[0].chunk_id == len(chunks) - 1
    assert retriever.last_rerank_seconds is not None


def test_rerank_is_off_by_default() -> None:
    assert Settings().rerank is False
    assert retriever_name(Settings()) == "hybrid"


def test_flag_turns_hybrid_into_hybrid_rerank(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("settings:\n  rerank: true\n  rerank_model: some/model\n" + MODELS)
    assert retriever_name(read_config(path).settings) == "hybrid_rerank"
    assert retriever_name(Settings(retriever="hybrid_rerank")) == "hybrid_rerank"
    assert retriever_name(Settings(retriever="bm25")) == "bm25"


def test_rerank_needs_hybrid(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("settings:\n  retriever: bm25\n  rerank: true\n" + MODELS)
    with pytest.raises(ConfigError, match="rerank needs retriever hybrid"):
        read_config(path)


def test_committed_config_has_rerank_off() -> None:
    settings = read_config(Path(__file__).parents[1] / "config.yaml").settings
    assert settings.rerank is False
    assert settings.rerank_model


class FakeCrossEncoder:
    loads: ClassVar[list[str]] = []

    def __init__(self, model_id: str) -> None:
        FakeCrossEncoder.loads.append(model_id)

    def predict(self, pairs, convert_to_numpy):
        return np.array([float(len(text)) for _, text in pairs], dtype=np.float32)


@pytest.fixture
def fake_ce(monkeypatch: pytest.MonkeyPatch):
    # A stand-in module, so no model is downloaded and torch is not imported.
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeCrossEncoder.loads = []
    rerank_module.load_cross_encoder.cache_clear()
    yield FakeCrossEncoder
    rerank_module.load_cross_encoder.cache_clear()


def test_cross_encode_loads_the_model_once(fake_ce) -> None:
    settings = Settings(rerank_model="some/reranker")
    first = rerank_module.cross_encode("q", ["a", "bbb"], settings)
    rerank_module.cross_encode("q", ["cc"], settings)
    assert fake_ce.loads == ["some/reranker"]
    assert first.tolist() == [1.0, 3.0]
    assert first.dtype == np.float64


def test_cross_encode_needs_a_model_id(fake_ce) -> None:
    with pytest.raises(ConfigError, match="rerank_model"):
        rerank_module.cross_encode("q", ["a"], Settings())
