import sys
import types
from typing import ClassVar

import numpy as np
import pytest

from changesrequested.config import Settings
from changesrequested.indexing import embed as embed_module


class FakeSentenceTransformer:
    loads: ClassVar[list[str]] = []

    def __init__(self, model_id: str) -> None:
        FakeSentenceTransformer.loads.append(model_id)

    def encode(self, texts, normalize_embeddings, convert_to_numpy):
        return np.ones((len(texts), 3), dtype=np.float64)


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch):
    # A stand-in module, so no model is downloaded and torch is not imported.
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeSentenceTransformer.loads = []
    embed_module.load_model.cache_clear()
    yield FakeSentenceTransformer
    embed_module.load_model.cache_clear()


def test_embed_loads_the_model_once(fake_st) -> None:
    settings = Settings(embedding_model="some/model")
    first = embed_module.embed(["a"], settings)
    second = embed_module.embed(["b", "c"], settings)
    assert fake_st.loads == ["some/model"]
    assert first.shape == (1, 3) and second.shape == (2, 3)
    assert second.dtype == np.float32


def test_embed_caches_per_model_id(fake_st) -> None:
    embed_module.embed(["a"], Settings(embedding_model="one/model"))
    embed_module.embed(["a"], Settings(embedding_model="two/model"))
    embed_module.embed(["a"], Settings(embedding_model="one/model"))
    assert fake_st.loads == ["one/model", "two/model"]
