"""Embed text with the one sentence-transformers model fixed in config.yaml."""

from functools import cache
from typing import Any

import numpy as np

from changesrequested.config import ConfigError, Settings


def embedding_model_id(settings: Settings) -> str:
    if not settings.embedding_model:
        raise ConfigError("settings.embedding_model is not set in config.yaml")
    return settings.embedding_model


@cache
def load_model(model_id: str) -> Any:
    """The SentenceTransformer for model_id, loaded once per process.

    Every vector query calls `embed`, so reloading the model each time would
    dominate query latency.
    """
    # Imported here so commands that never embed do not load torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


def embed(texts: list[str], settings: Settings) -> np.ndarray:
    """Unit-length float32 vectors, one row per text, for cosine search."""
    model = load_model(embedding_model_id(settings))
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype(np.float32)
