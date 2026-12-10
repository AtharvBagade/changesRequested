from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import RawCompletion, Usage, validate
from changesrequested.models.cache import ResponseCache
from changesrequested.models.claude import ClaudeAdapter
from changesrequested.models.factory import UnsupportedProviderError, make_adapter

ENTRY = CloudModel(name="claude-main", provider="anthropic", model="claude-fake-id")


class Verdict(BaseModel):
    sufficient: bool
    missing: list[str]


class FakeMessages:
    """Stands in for client.messages; records every request."""

    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self.text),
            ],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
        )


def fake_adapter(
    text: str, cache: ResponseCache | None = None, stop_reason: str = "end_turn"
) -> tuple[ClaudeAdapter, FakeMessages]:
    messages = FakeMessages(text, stop_reason)
    client = SimpleNamespace(messages=messages)
    return ClaudeAdapter(ENTRY, cache, client=client), messages  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_valid_output_returns_object_usage_and_latency() -> None:
    adapter, _ = fake_adapter('{"sufficient": true, "missing": []}')

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.ok
    assert result.output == Verdict(sufficient=True, missing=[])
    assert result.usage == Usage(tokens_in=120, tokens_out=30)
    assert result.latency_s >= 0
    assert result.model == "claude-fake-id"
    assert result.failure is None
    assert not result.cached


def test_request_uses_config_model_id_and_json_schema_output() -> None:
    adapter, messages = fake_adapter('{"sufficient": true, "missing": []}')

    adapter.generate_structured("is it enough?", Verdict)

    (call,) = messages.calls
    assert call["model"] == "claude-fake-id"
    assert call["messages"] == [{"role": "user", "content": "is it enough?"}]
    fmt = call["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["properties"]) == {"sufficient", "missing"}
    assert "temperature" not in call


def test_schema_failure_is_reported_not_raised() -> None:
    adapter, _ = fake_adapter('{"sufficient": "maybe"}')

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.output is None
    assert not result.ok
    assert result.failure is not None
    assert result.failure.raw_text == '{"sufficient": "maybe"}'
    assert "sufficient" in result.failure.error
    assert "missing" in result.failure.error
    assert result.usage.tokens_in == 120


def test_invalid_json_is_a_schema_failure() -> None:
    adapter, _ = fake_adapter("not json")

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unfinished_response_is_a_failure(stop_reason: str) -> None:
    adapter, _ = fake_adapter('{"sufficient": true, "missing": []}', None, stop_reason)

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert stop_reason in result.failure.error


def test_cache_hit_makes_no_api_call(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    adapter, messages = fake_adapter('{"sufficient": false, "missing": ["x"]}', cache)

    first = adapter.generate_structured("p", Verdict)
    second = adapter.generate_structured("p", Verdict)

    assert len(messages.calls) == 1
    assert not first.cached
    assert second.cached
    assert second.output == first.output
    assert second.usage == first.usage
    assert second.latency_s == first.latency_s


def test_cache_survives_a_new_adapter(tmp_path: Path) -> None:
    adapter, _ = fake_adapter(
        '{"sufficient": true, "missing": []}', ResponseCache(tmp_path)
    )
    adapter.generate_structured("p", Verdict)

    # No client and no key: a hit must not touch the API at all.
    fresh = ClaudeAdapter(ENTRY, ResponseCache(tmp_path))
    result = fresh.generate_structured("p", Verdict)

    assert result.cached
    assert result.output == Verdict(sufficient=True, missing=[])


def test_cached_schema_failure_is_still_a_failure(tmp_path: Path) -> None:
    adapter, messages = fake_adapter("{}", ResponseCache(tmp_path))

    adapter.generate_structured("p", Verdict)
    result = adapter.generate_structured("p", Verdict)

    assert len(messages.calls) == 1
    assert result.cached
    assert result.failure is not None
    assert result.failure.raw_text == "{}"


class OtherSchema(BaseModel):
    sufficient: bool


def test_cache_key_covers_prompt_schema_and_entry() -> None:
    other_entry = ENTRY.model_copy(update={"model": "claude-other-id"})
    base = ResponseCache.key("p", Verdict, ENTRY)

    assert base == ResponseCache.key("p", Verdict, ENTRY)
    assert base != ResponseCache.key("q", Verdict, ENTRY)
    assert base != ResponseCache.key("p", OtherSchema, ENTRY)
    assert base != ResponseCache.key("p", Verdict, other_entry)


def test_validate_round_trips_raw_completion() -> None:
    raw = RawCompletion(
        text='{"sufficient": true, "missing": []}', usage=Usage(1, 2), latency_s=0.5
    )

    result = validate(raw, Verdict, model="m")

    assert result.output == Verdict(sufficient=True, missing=[])
    assert result.usage == Usage(1, 2)
    assert result.latency_s == 0.5


def test_factory_builds_claude_adapter_with_cache(tmp_path: Path) -> None:
    adapter = make_adapter(ENTRY, cache_dir=tmp_path)

    assert isinstance(adapter, ClaudeAdapter)
    assert adapter.entry is ENTRY
    assert adapter.cache is not None
    assert adapter.cache.directory == tmp_path


def test_factory_can_disable_cache() -> None:
    adapter = make_adapter(ENTRY, cache_dir=None)

    assert isinstance(adapter, ClaudeAdapter)
    assert adapter.cache is None


def test_factory_rejects_provider_without_adapter() -> None:
    # Every real provider has an adapter, so build an entry that skips validation.
    entry = LocalModel.model_construct(
        name="local-x", provider="nope", model="local-x", endpoint="http://x/v1"
    )

    with pytest.raises(UnsupportedProviderError, match="nope"):
        make_adapter(entry)
