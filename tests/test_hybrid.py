from pathlib import Path

import numpy as np
import pytest

from changesrequested.config import ConfigError, Settings, read_config
from changesrequested.indexing.build import chunk_repo
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import ScoredChunk
from changesrequested.retrieval.bm25 import BM25Retriever
from changesrequested.retrieval.factory import make_retriever
from changesrequested.retrieval.hybrid import RRF_K, HybridRetriever, rrf_scores
from changesrequested.retrieval.vector import VectorRetriever

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "retrieval_repo"
# Windows larger than any fixture file, so each file is one chunk.
SETTINGS = Settings(naive_chunk_lines=100, naive_chunk_overlap=0)
VOCAB = ["cart", "discount", "email", "logging", "user"]
MODELS = (
    "models:\n  - name: m\n    provider: ollama\n    model: x\n"
    "    endpoint: http://localhost:1\n"
)


def fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    """Counts of VOCAB words: deterministic, no model."""
    return np.array(
        [[text.lower().count(word) for word in VOCAB] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return chunk_repo(FIXTURE_REPO, "naive", SETTINGS)


def build(name: str, chunks: list[Chunk]):
    vectors = fake_embed([c.text for c in chunks], SETTINGS)
    return make_retriever(name, chunks, vectors, SETTINGS, embed_fn=fake_embed)


class FixedRanking:
    """A retriever that returns a fixed list of chunk ids, best first."""

    def __init__(self, chunks: list[Chunk], ids: list[int]) -> None:
        self.hits = [ScoredChunk(i, chunks[i], float(-n)) for n, i in enumerate(ids)]
        self.asked: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked.append(k)
        return self.hits[:k]


def test_rrf_scores_sum_reciprocal_ranks(chunks: list[Chunk]) -> None:
    a = FixedRanking(chunks, [0, 1]).hits
    b = FixedRanking(chunks, [1, 2]).hits
    assert rrf_scores([a, b]) == pytest.approx(
        {
            0: 1 / (RRF_K + 1),
            1: 1 / (RRF_K + 2) + 1 / (RRF_K + 1),
            2: 1 / (RRF_K + 2),
        }
    )


def test_fused_results_include_items_from_both_lists(chunks: list[Chunk]) -> None:
    hybrid = HybridRetriever(FixedRanking(chunks, [0, 1]), FixedRanking(chunks, [2, 3]))
    hits = hybrid.retrieve("q", 4)
    ids = [hit.chunk_id for hit in hits]
    # Equal ranks tie, so the lower chunk id goes first.
    assert ids == [0, 2, 1, 3]
    assert all(chunks[hit.chunk_id] == hit.chunk for hit in hits)


def test_fused_real_retrievers_include_items_from_both(chunks: list[Chunk]) -> None:
    # BM25 matches only add_item in cart.py ("emails" is not a token of
    # users.py); the fake embedding counts "email", so it ranks users.py first.
    query = "add_item emails"
    bm25_files = {h.chunk.file for h in build("bm25", chunks).retrieve(query, 4)}
    vector_top = build("vector", chunks).retrieve(query, 1)[0].chunk.file
    hybrid_files = [h.chunk.file for h in build("hybrid", chunks).retrieve(query, 2)]
    assert bm25_files == {"shop/cart.py"}
    assert vector_top == "shop/users.py"
    assert set(hybrid_files) == {"shop/cart.py", "shop/users.py"}


def test_item_in_both_lists_beats_item_first_in_one(chunks: list[Chunk]) -> None:
    hybrid = HybridRetriever(FixedRanking(chunks, [0, 3]), FixedRanking(chunks, [1, 3]))
    assert [hit.chunk_id for hit in hybrid.retrieve("q", 1)] == [3]


def test_pulls_candidates_deeper_than_k(chunks: list[Chunk]) -> None:
    lexical = FixedRanking(chunks, [0])
    dense = FixedRanking(chunks, [1, 2, 3])
    hits = HybridRetriever(lexical, dense).retrieve("q", 2)
    assert len(hits) == 2
    assert lexical.asked[0] > 2 and dense.asked[0] > 2


def test_hybrid_edge_cases(chunks: list[Chunk]) -> None:
    hybrid = build("hybrid", chunks)
    assert hybrid.retrieve("cart", 0) == []
    assert hybrid.retrieve("  ", 5) == []
    with pytest.raises(ValueError, match="k must not be negative"):
        hybrid.retrieve("cart", -1)
    empty = make_retriever("hybrid", [], np.zeros((0, 5)), SETTINGS, fake_embed)
    assert empty.retrieve("cart", 5) == []


def test_hybrid_results_are_unique_and_sorted(chunks: list[Chunk]) -> None:
    hits = build("hybrid", chunks).retrieve("cart discount user", 10)
    assert len({h.chunk_id for h in hits}) == len(hits) <= len(chunks)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_factory_builds_each_retriever(chunks: list[Chunk]) -> None:
    assert isinstance(build("bm25", chunks), BM25Retriever)
    assert isinstance(build("vector", chunks), VectorRetriever)
    assert isinstance(build("hybrid", chunks), HybridRetriever)


def test_factory_rejects_unknown_name(chunks: list[Chunk]) -> None:
    with pytest.raises(ValueError, match="unknown retriever 'splade'.*bm25"):
        build("splade", chunks)


def test_config_selects_the_retriever(tmp_path: Path, chunks: list[Chunk]) -> None:
    assert Settings().retriever == "hybrid"
    path = tmp_path / "config.yaml"
    path.write_text("settings:\n  retriever: bm25\n" + MODELS)
    settings = read_config(path).settings
    assert settings.retriever == "bm25"
    vectors = fake_embed([c.text for c in chunks], settings)
    retriever = make_retriever(settings.retriever, chunks, vectors, settings)
    assert isinstance(retriever, BM25Retriever)


def test_config_rejects_unknown_retriever(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("settings:\n  retriever: splade\n" + MODELS)
    with pytest.raises(ConfigError, match="settings.retriever"):
        read_config(path)
