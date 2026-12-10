"""Cross-encoder reranking of a first-stage retriever's top candidates."""

import time
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np

from changesrequested.config import ConfigError, Settings
from changesrequested.retrieval.base import Retriever, ScoredChunk, check_k

# How many first-stage results the cross-encoder rescores. The cross-encoder
# reads query and chunk together, one forward pass per candidate, so its cost
# grows linearly with this number, unlike the hybrid fusion depth (50), which
# is nearly free. 20 is 2.5 times the largest k in Study A (8), so it can still
# lift a relevant chunk that hybrid ranked well below the cut, while keeping
# the added latency to a fraction of rescoring all 50.
RERANK_DEPTH = 20

ScoreFn = Callable[[str, list[str], Settings], np.ndarray]


def rerank_model_id(settings: Settings) -> str:
    if not settings.rerank_model:
        raise ConfigError("settings.rerank_model is not set in config.yaml")
    return settings.rerank_model


@cache
def load_cross_encoder(model_id: str) -> Any:
    """The CrossEncoder for model_id, loaded once per process."""
    # Imported here so commands that never rerank do not load torch.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_id)


def cross_encode(query: str, texts: list[str], settings: Settings) -> np.ndarray:
    """One relevance score per text for query, higher is more relevant."""
    model = load_cross_encoder(rerank_model_id(settings))
    scores = model.predict([(query, text) for text in texts], convert_to_numpy=True)
    return np.asarray(scores, dtype=np.float64).reshape(-1)


class RerankRetriever:
    """Rescores the top `RERANK_DEPTH` results of `first` with a cross-encoder.

    The score is the cross-encoder's; ties break on the lower chunk id.
    `last_rerank_seconds` holds the wall time of the most recent cross-encoder
    call, so the latency reranking adds on top of `first` can be read after
    each `retrieve`. It is None before the first call and 0.0 when there was
    nothing to rerank. The first call in a process also loads the model, so
    warm up with one query before timing.
    """

    def __init__(
        self, first: Retriever, settings: Settings, score_fn: ScoreFn = cross_encode
    ) -> None:
        self.first = first
        self.settings = settings
        self.score_fn = score_fn
        self.last_rerank_seconds: float | None = None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        check_k(k)
        self.last_rerank_seconds = 0.0
        if k == 0 or not query.strip():
            return []
        candidates = self.first.retrieve(query, max(k, RERANK_DEPTH))
        if not candidates:
            return []
        start = time.perf_counter()
        scores = self.score_fn(
            query, [hit.chunk.text for hit in candidates], self.settings
        )
        self.last_rerank_seconds = time.perf_counter() - start
        rescored = [
            ScoredChunk(hit.chunk_id, hit.chunk, float(score))
            for hit, score in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return rescored[:k]
