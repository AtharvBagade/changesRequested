"""Cosine similarity between the embedded query and the stored chunk vectors."""

from collections.abc import Callable

import numpy as np

from changesrequested.config import Settings
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import ScoredChunk, check_k, top_k

EmbedFn = Callable[[list[str], Settings], np.ndarray]


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length. A zero row stays zero and scores 0."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class VectorRetriever:
    """Ranks chunks by cosine similarity to the query embedding.

    Row i of `vectors` is chunk i, as `read_store` returns them. The query
    must be embedded with the same model as the index, so `embed_fn` defaults
    to the configured `embed`; tests pass a fake.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        settings: Settings,
        embed_fn: EmbedFn = embed,
    ) -> None:
        if len(chunks) and (vectors.ndim != 2 or len(vectors) != len(chunks)):
            raise ValueError(
                f"need one vector row per chunk: {len(chunks)} chunks, "
                f"vectors of shape {vectors.shape}"
            )
        self.chunks = chunks
        self.settings = settings
        self.embed_fn = embed_fn
        # Normalized here rather than trusting embed, so cosine holds for any
        # stored vectors.
        self._unit = unit_rows(vectors.astype(np.float64)) if chunks else None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        check_k(k)
        if self._unit is None or not query.strip() or k == 0:
            return []
        query_vector = self.embed_fn([query], self.settings).astype(np.float64)
        scores = self._unit @ unit_rows(query_vector)[0]
        return top_k(self.chunks, scores, k)
