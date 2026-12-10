from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types
from pydantic import BaseModel

from changesrequested.config import CloudModel
from changesrequested.models.base import Usage
from changesrequested.models.cache import ResponseCache
from changesrequested.models.factory import make_adapter
from changesrequested.models.gemini import GeminiAdapter, MissingKeyError

ENTRY = CloudModel(name="gemini-main", provider="google", model="gemini-fake-id")
OK = '{"sufficient": true, "missing": []}'


class Verdict(BaseModel):
    sufficient: bool
    missing: list[str]


def response(
    text: str = OK,
    finish_reason: types.FinishReason | None = types.FinishReason.STOP,
    blocked: bool = False,
) -> SimpleNamespace:
    candidate = SimpleNamespace(
        content=SimpleNamespace(
            parts=[
                SimpleNamespace(text="thinking...", thought=True),
                SimpleNamespace(text=text, thought=None),
            ]
        ),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(
        candidates=[] if blocked else [candidate],
        prompt_feedback=SimpleNamespace(
            block_reason=types.BlockedReason.SAFETY if blocked else None
        ),
        usage_metadata=SimpleNamespace(
            prompt_token_count=120, candidates_token_count=30, thoughts_token_count=12
        ),
    )


class FakeModels:
    """Stands in for client.models; records every request."""

    def __init__(self, reply: SimpleNamespace) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.reply


def fake_adapter(
    reply: SimpleNamespace | None = None, cache: ResponseCache | None = None
) -> tuple[GeminiAdapter, FakeModels]:
    models = FakeModels(reply or response())
    client = SimpleNamespace(models=models)
    return GeminiAdapter(ENTRY, cache, client=client), models  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def test_valid_output_returns_object_usage_and_latency() -> None:
    adapter, _ = fake_adapter()

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.ok
    assert result.output == Verdict(sufficient=True, missing=[])
    # Thinking tokens count in tokens_out, as for Claude.
    assert result.usage == Usage(tokens_in=120, tokens_out=42)
    assert result.latency_s >= 0
    assert result.model == "gemini-fake-id"
    assert result.failure is None
    assert not result.cached


def test_request_uses_config_model_id_json_schema_and_temperature_zero() -> None:
    adapter, models = fake_adapter()

    adapter.generate_structured("is it enough?", Verdict)

    (call,) = models.calls
    assert call["model"] == "gemini-fake-id"
    assert call["contents"] == "is it enough?"
    config = call["config"]
    assert config.temperature == 0
    assert config.response_mime_type == "application/json"
    assert set(config.response_json_schema["properties"]) == {"sufficient", "missing"}


def test_schema_failure_is_reported_not_raised() -> None:
    adapter, _ = fake_adapter(response('{"sufficient": "maybe"}'))

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert result.failure.raw_text == '{"sufficient": "maybe"}'
    assert "missing" in result.failure.error
    assert result.usage.tokens_in == 120


def test_invalid_json_is_a_schema_failure() -> None:
    adapter, _ = fake_adapter(response("not json"))

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None


@pytest.mark.parametrize(
    "reason",
    [types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY, types.FinishReason.OTHER],
)
def test_unfinished_response_is_a_failure(reason: types.FinishReason) -> None:
    adapter, _ = fake_adapter(response(finish_reason=reason))

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert f"finish_reason={reason.name}" in result.failure.error


def test_blocked_prompt_is_a_failure() -> None:
    adapter, _ = fake_adapter(response(blocked=True))

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert result.failure.error == "block_reason=SAFETY"
    assert result.failure.raw_text == ""


def test_cache_hit_makes_no_api_call(tmp_path: Path) -> None:
    adapter, models = fake_adapter(cache=ResponseCache(tmp_path))

    first = adapter.generate_structured("p", Verdict)
    second = adapter.generate_structured("p", Verdict)

    assert len(models.calls) == 1
    assert second.cached
    assert second.output == first.output
    assert second.usage == first.usage


def test_cache_survives_a_new_adapter(tmp_path: Path) -> None:
    adapter, _ = fake_adapter(cache=ResponseCache(tmp_path))
    adapter.generate_structured("p", Verdict)

    # No client and no key: a hit must not touch the API at all.
    fresh = GeminiAdapter(ENTRY, ResponseCache(tmp_path))
    result = fresh.generate_structured("p", Verdict)

    assert result.cached
    assert result.output == Verdict(sufficient=True, missing=[])


def test_missing_key_raises_before_any_call() -> None:
    adapter = GeminiAdapter(ENTRY)

    with pytest.raises(MissingKeyError, match="GEMINI_API_KEY"):
        adapter.generate_structured("p", Verdict)


def test_client_uses_gemini_api_key_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")

    client = GeminiAdapter(ENTRY).client

    assert client._api_client.api_key == "test-gemini-key"
    assert not client._api_client.vertexai


def test_factory_builds_gemini_adapter_with_cache(tmp_path: Path) -> None:
    adapter = make_adapter(ENTRY, cache_dir=tmp_path)

    assert isinstance(adapter, GeminiAdapter)
    assert adapter.entry is ENTRY
    assert adapter.cache is not None
    assert adapter.cache.directory == tmp_path
