"""Real-call smoke tests. Most cost money, so plain `pytest` deselects them.

Run with: pytest -m manual tests/test_models_manual.py
Each cloud test needs its key (ANTHROPIC_API_KEY, GEMINI_API_KEY) and a real
model id for its entry (claude-main, gemini-main) in config.yaml, and skips
without the key. The local test needs the local-main server running; it is free.
"""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from pydantic import BaseModel

from changesrequested.config import read_config
from changesrequested.models.factory import make_adapter

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.manual


class Capital(BaseModel):
    country: str
    capital: str


def test_claude_smoke(tmp_path: Path) -> None:
    load_dotenv(REPO / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    entry = read_config(REPO / "config.yaml").get_model("claude-main")
    adapter = make_adapter(entry, cache_dir=tmp_path)

    prompt = "Return the capital of France as JSON with keys country and capital."
    result = adapter.generate_structured(prompt, Capital)

    assert result.failure is None, result.failure
    assert result.output is not None
    assert result.output.capital.lower() == "paris"
    assert result.usage.tokens_in > 0
    assert result.usage.tokens_out > 0
    assert result.latency_s > 0

    again = adapter.generate_structured(prompt, Capital)
    assert again.cached
    assert again.output == result.output


def test_gemini_smoke(tmp_path: Path) -> None:
    load_dotenv(REPO / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set")
    entry = read_config(REPO / "config.yaml").get_model("gemini-main")
    adapter = make_adapter(entry, cache_dir=tmp_path)

    prompt = "Return the capital of France as JSON with keys country and capital."
    result = adapter.generate_structured(prompt, Capital)

    assert result.failure is None, result.failure
    assert result.output is not None
    assert result.output.capital.lower() == "paris"
    assert result.usage.tokens_in > 0
    assert result.usage.tokens_out > 0
    assert result.latency_s > 0

    again = adapter.generate_structured(prompt, Capital)
    assert again.cached
    assert again.output == result.output


def test_local_smoke(tmp_path: Path) -> None:
    """Needs the local-main server running (Ollama: `ollama serve`). Free."""
    entry = read_config(REPO / "config.yaml").get_model("local-main")
    adapter = make_adapter(entry, cache_dir=tmp_path)

    prompt = "Return the capital of France as JSON with keys country and capital."
    result = adapter.generate_structured(prompt, Capital)
    print(f"\nlocal-main {result.model}: {result.latency_s:.2f}s, {result.usage}")

    assert result.failure is None, result.failure
    assert result.output is not None
    assert result.output.capital.lower() == "paris"
    assert result.usage.tokens_in > 0
    assert result.usage.tokens_out > 0
    assert result.latency_s > 0

    again = adapter.generate_structured(prompt, Capital)
    assert again.cached
    assert again.output == result.output
