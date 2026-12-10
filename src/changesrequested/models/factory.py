"""Build an adapter from a config.yaml model entry.

Each provider maps to an adapter class by import path, so a provider's SDK is
imported only when that provider is used. Register a new adapter with one line
in `ADAPTERS`.
"""

import importlib
from pathlib import Path

from changesrequested.config import AnyModel
from changesrequested.models.base import ModelAdapter
from changesrequested.models.cache import DEFAULT_CACHE_DIR, ResponseCache

ADAPTERS: dict[str, str] = {
    "anthropic": "changesrequested.models.claude:ClaudeAdapter",
    "ollama": "changesrequested.models.local:LocalAdapter",
    "vllm": "changesrequested.models.local:LocalAdapter",
    "google": "changesrequested.models.gemini:GeminiAdapter",
    # Tests and CI only; never listed in the committed config.yaml.
    "mock": "changesrequested.models.mock:MockAdapter",
}


class UnsupportedProviderError(Exception):
    """No adapter is registered for the entry's provider."""


def make_adapter(
    entry: AnyModel,
    *,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    cache_salt: str | None = None,
) -> ModelAdapter:
    """Return the adapter for `entry`, caching under `cache_dir` (None: off).

    `cache_salt` goes into every cache key (see models/cache.py).
    """
    target = ADAPTERS.get(entry.provider)
    if target is None:
        raise UnsupportedProviderError(
            f"no adapter for provider '{entry.provider}' (model '{entry.name}')"
        )
    module_name, class_name = target.split(":")
    adapter_class = getattr(importlib.import_module(module_name), class_name)
    cache = ResponseCache(cache_dir, cache_salt) if cache_dir is not None else None
    return adapter_class(entry, cache)
