"""The retriever interface and its result type.

Every retriever is built from a loaded index (`read_store(index_dir(...))`)
and implements `retrieve(query, k)`, which returns at most k scored chunks,
best first. Ties break on the lower chunk id, so a ranking is reproducible.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from changesrequested.indexing.store import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved chunk, its id in the index store and the retriever's score.

    `chunk_id` is the chunk's row in the store, so it identifies the chunk
    across retrievers. Scores are only comparable within one retriever.
    """

    chunk_id: int
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """At most k chunks for query, sorted best first."""
        ...


def check_k(k: int) -> None:
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")


def top_k(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[ScoredChunk]:
    """The k highest scores, best first, ties broken by lower chunk id."""
    ids = np.arange(len(scores))
    # lexsort sorts by the last key first: score descending, then id ascending.
    order = np.lexsort((ids, -scores))[:k]
    return [ScoredChunk(int(i), chunks[i], float(scores[i])) for i in order]
