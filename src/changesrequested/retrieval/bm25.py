"""BM25 (Okapi, rank_bm25 defaults) over chunk text."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import ScoredChunk, check_k, top_k

WORD = re.compile(r"[A-Za-z0-9_]+")
# Parts of one underscore-free word: "HTTPServer2" -> HTTP, Server, 2.
PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercased identifiers, each followed by its parts if it has several.

    Code names one idea many ways: `apply_discount`, `applyDiscount`, "apply
    the discount". Keeping the whole identifier rewards exact name matches,
    and adding its snake_case and CamelCase parts lets a query match a
    differently spelled name or plain words. Punctuation is dropped.
    """
    tokens = []
    for word in WORD.findall(text):
        tokens.append(word.lower())
        parts = [p.lower() for piece in word.split("_") for p in PART.findall(piece)]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25Retriever:
    """Ranks chunks by BM25 over `tokenize(chunk.text)`.

    Returns only chunks that score above zero, so it can return fewer than k.
    A chunk that shares no token with the query is not a lexical match.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # BM25Okapi divides by the corpus size, so an empty index has no model.
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        check_k(k)
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or k == 0:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        return [hit for hit in top_k(self.chunks, scores, k) if hit.score > 0]
