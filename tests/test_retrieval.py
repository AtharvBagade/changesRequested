from pathlib import Path

import numpy as np
import pytest

from changesrequested.config import Settings
from changesrequested.indexing.build import chunk_repo
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import Retriever, ScoredChunk
from changesrequested.retrieval.bm25 import BM25Retriever, tokenize
from changesrequested.retrieval.vector import VectorRetriever

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "retrieval_repo"
# Windows larger than any fixture file, so each file is one chunk.
SETTINGS = Settings(naive_chunk_lines=100, naive_chunk_overlap=0)
VOCAB = ["cart", "discount", "email", "logging", "user"]


def fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    """Counts of VOCAB words: deterministic, not unit length, no model."""
    return np.array(
        [[text.lower().count(word) for word in VOCAB] for text in texts],
        dtype=np.float32,
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return chunk_repo(FIXTURE_REPO, "naive", SETTINGS)


def file_of(hit: ScoredChunk) -> str:
    return hit.chunk.file


def bm25(chunks: list[Chunk]) -> BM25Retriever:
    return BM25Retriever(chunks)


def vector(chunks: list[Chunk]) -> VectorRetriever:
    vectors = fake_embed([c.text for c in chunks], SETTINGS)
    return VectorRetriever(chunks, vectors, SETTINGS, embed_fn=fake_embed)


def test_fixture_is_one_chunk_per_file(chunks: list[Chunk]) -> None:
    assert [c.file for c in chunks] == [
        "shop/cart.py",
        "shop/logs.py",
        "shop/pricing.py",
        "shop/users.py",
    ]


def test_tokenize_keeps_identifiers_and_their_parts() -> None:
    assert tokenize("apply_discount(total)") == [
        "apply_discount",
        "apply",
        "discount",
        "total",
    ]
    assert tokenize("lookupUser HTTPServer") == [
        "lookupuser",
        "lookup",
        "user",
        "httpserver",
        "http",
        "server",
    ]
    assert tokenize("a + b == 2") == ["a", "b", "2"]


@pytest.mark.parametrize("make", [bm25, vector])
def test_implements_retriever(chunks: list[Chunk], make) -> None:
    retriever: Retriever = make(chunks)
    hits = retriever.retrieve("discount", 2)
    assert 1 <= len(hits) <= 2
    assert all(isinstance(hit, ScoredChunk) for hit in hits)
    assert all(isinstance(hit.score, float) for hit in hits)
    assert all(chunks[hit.chunk_id] == hit.chunk for hit in hits)
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_bm25_finds_exact_identifier(chunks: list[Chunk]) -> None:
    hits = bm25(chunks).retrieve("apply_discount", 3)
    assert [file_of(hit) for hit in hits] == ["shop/pricing.py"]


def test_bm25_matches_identifier_parts(chunks: list[Chunk]) -> None:
    # "lookup user" matches lookupUser through its CamelCase parts.
    assert file_of(bm25(chunks).retrieve("lookup user", 1)[0]) == "shop/users.py"
    # "shopping cart" matches ShoppingCart.
    assert file_of(bm25(chunks).retrieve("shopping cart", 1)[0]) == "shop/cart.py"


def test_bm25_drops_chunks_with_no_matching_token(chunks: list[Chunk]) -> None:
    assert bm25(chunks).retrieve("logging", 10)[0].chunk.file == "shop/logs.py"
    assert len(bm25(chunks).retrieve("logging", 10)) == 1
    assert bm25(chunks).retrieve("nonexistentword", 10) == []


def test_vector_ranks_by_cosine(chunks: list[Chunk]) -> None:
    hits = vector(chunks).retrieve("send the user an email", 4)
    assert file_of(hits[0]) == "shop/users.py"
    assert 0 < hits[0].score <= 1
    # Vector search ranks every chunk, even those with no similarity.
    assert [hit.score for hit in hits[1:]] == [0.0, 0.0, 0.0]


def test_vector_normalizes_stored_vectors() -> None:
    chunks = [Chunk("a.py", None, 1, 1, "a"), Chunk("b.py", None, 1, 1, "b")]
    # Same direction, different lengths: both have cosine 1 with the query.
    vectors = np.array([[10.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    retriever = VectorRetriever(
        chunks, vectors, SETTINGS, embed_fn=lambda texts, s: np.array([[3.0, 0.0]])
    )
    hits = retriever.retrieve("q", 2)
    assert [hit.score for hit in hits] == pytest.approx([1.0, 1.0])


def test_vector_ties_break_on_lower_chunk_id(chunks: list[Chunk]) -> None:
    # The query has no VOCAB word, so every chunk scores 0.
    hits = vector(chunks).retrieve("nothing relevant", 4)
    assert [hit.chunk_id for hit in hits] == [0, 1, 2, 3]
    assert all(hit.score == 0.0 for hit in hits)


def test_bm25_ties_break_on_lower_chunk_id() -> None:
    chunks = [Chunk(f"{i}.py", None, 1, 1, "same words") for i in range(3)]
    chunks.append(Chunk("other.py", None, 1, 1, "different text here"))
    hits = BM25Retriever(chunks).retrieve("same", 3)
    assert [hit.chunk_id for hit in hits] == [0, 1, 2]


@pytest.mark.parametrize("make", [bm25, vector])
def test_k_larger_than_index_returns_every_match(chunks: list[Chunk], make) -> None:
    hits = make(chunks).retrieve("cart discount", 50)
    assert 0 < len(hits) <= len(chunks)
    assert len({hit.chunk_id for hit in hits}) == len(hits)


@pytest.mark.parametrize("make", [bm25, vector])
def test_k_zero_and_blank_query_return_nothing(chunks: list[Chunk], make) -> None:
    retriever = make(chunks)
    assert retriever.retrieve("cart", 0) == []
    assert retriever.retrieve("", 5) == []
    assert retriever.retrieve("   \n", 5) == []


@pytest.mark.parametrize("make", [bm25, vector])
def test_negative_k_is_an_error(chunks: list[Chunk], make) -> None:
    with pytest.raises(ValueError, match="k must not be negative"):
        make(chunks).retrieve("cart", -1)


def test_empty_index_returns_nothing() -> None:
    def never_embed(texts: list[str], settings: Settings) -> np.ndarray:
        raise AssertionError("should not embed against an empty index")

    assert BM25Retriever([]).retrieve("cart", 5) == []
    empty = np.zeros((0, 4), dtype=np.float32)
    retriever = VectorRetriever([], empty, SETTINGS, embed_fn=never_embed)
    assert retriever.retrieve("cart", 5) == []


def test_vector_rejects_mismatched_vectors(chunks: list[Chunk]) -> None:
    with pytest.raises(ValueError, match="one vector row per chunk"):
        VectorRetriever(chunks, np.zeros((1, 4)), SETTINGS, embed_fn=fake_embed)
