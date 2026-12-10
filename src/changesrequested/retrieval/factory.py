"""Build a retriever by name from a loaded index."""

from typing import get_args

import numpy as np

from changesrequested.config import RetrieverName, Settings
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import Chunk
from changesrequested.retrieval.base import Retriever
from changesrequested.retrieval.bm25 import BM25Retriever
from changesrequested.retrieval.hybrid import HybridRetriever
from changesrequested.retrieval.rerank import RerankRetriever, ScoreFn, cross_encode
from changesrequested.retrieval.vector import EmbedFn, VectorRetriever

RETRIEVERS: tuple[str, ...] = get_args(RetrieverName)


def retriever_name(settings: Settings) -> str:
    """The retriever a review uses: settings.retriever, with rerank applied.

    `rerank: true` turns `hybrid` into `hybrid_rerank`. Setting
    `retriever: hybrid_rerank` directly does the same. Study A ignores this
    and passes each config's retriever name to `make_retriever`.
    """
    if settings.rerank and settings.retriever == "hybrid":
        return "hybrid_rerank"
    return settings.retriever


def make_retriever(
    name: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    settings: Settings,
    embed_fn: EmbedFn = embed,
    score_fn: ScoreFn = cross_encode,
) -> Retriever:
    """The retriever called name (`retriever_name(settings)` in callers).

    `chunks` and `vectors` come from `read_store`. `score_fn` is the
    cross-encoder used by `hybrid_rerank`; tests pass a fake. Unknown names
    raise ValueError listing the known ones.
    """
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "vector":
        return VectorRetriever(chunks, vectors, settings, embed_fn)
    if name in ("hybrid", "hybrid_rerank"):
        hybrid = HybridRetriever(
            BM25Retriever(chunks), VectorRetriever(chunks, vectors, settings, embed_fn)
        )
        if name == "hybrid":
            return hybrid
        return RerankRetriever(hybrid, settings, score_fn)
    raise ValueError(f"unknown retriever '{name}' (known: {', '.join(RETRIEVERS)})")
