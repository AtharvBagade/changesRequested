"""Build a retriever by name from a loaded index."""

from typing import get_args

import numpy as np

from changesrequested.config import RetrieverName, Settings
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import Retriever
from changesrequested.retrieval.bm25 import BM25Retriever
from changesrequested.retrieval.hybrid import HybridRetriever
from changesrequested.retrieval.vector import EmbedFn, VectorRetriever

RETRIEVERS: tuple[str, ...] = get_args(RetrieverName)


def make_retriever(
    name: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    settings: Settings,
    embed_fn: EmbedFn = embed,
) -> Retriever:
    """The retriever called name (`settings.retriever` by default in callers).

    `chunks` and `vectors` come from `read_store`. Unknown names raise
    ValueError listing the known ones.
    """
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "vector":
        return VectorRetriever(chunks, vectors, settings, embed_fn)
    if name == "hybrid":
        return HybridRetriever(
            BM25Retriever(chunks), VectorRetriever(chunks, vectors, settings, embed_fn)
        )
    raise ValueError(f"unknown retriever '{name}' (known: {', '.join(RETRIEVERS)})")
