from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import Usage
from changesrequested.models.cache import ResponseCache
from changesrequested.models.factory import make_adapter
from changesrequested.models.local import LocalAdapter

ENTRY = LocalModel(
    name="local-main",
    provider="ollama",
    model="local-fake-id",
    endpoint="http://127.0.0.1:9/v1",  # never contacted: every test uses a fake
)


class Verdict(BaseModel):
    sufficient: bool
    missing: list[str]


class FakeCompletions:
    """Stands in for client.chat.completions; records every request."""

    def __init__(
        self, text: str | None, finish_reason: str = "stop", usage: bool = True
    ) -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.usage = usage
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(role="assistant", content=self.text),
                    finish_reason=self.finish_reason,
                )
            ],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30)
            if self.usage
            else None,
        )


def fake_adapter(
    text: str | None,
    cache: ResponseCache | None = None,
    finish_reason: str = "stop",
    usage: bool = True,
) -> tuple[LocalAdapter, FakeCompletions]:
    completions = FakeCompletions(text, finish_reason, usage)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return LocalAdapter(ENTRY, cache, client=client), completions  # type: ignore[arg-type]


def test_valid_output_returns_object_usage_and_latency() -> None:
    adapter, _ = fake_adapter('{"sufficient": true, "missing": []}')

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.ok
    assert result.output == Verdict(sufficient=True, missing=[])
    assert result.usage == Usage(tokens_in=120, tokens_out=30)
    assert result.latency_s >= 0
    assert result.model == "local-fake-id"
    assert result.failure is None
    assert not result.cached


def test_request_uses_config_model_id_json_schema_and_temperature_zero() -> None:
    adapter, completions = fake_adapter('{"sufficient": true, "missing": []}')

    adapter.generate_structured("is it enough?", Verdict)

    (call,) = completions.calls
    assert call["model"] == "local-fake-id"
    assert call["messages"] == [{"role": "user", "content": "is it enough?"}]
    assert call["temperature"] == 0
    fmt = call["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "Verdict"
    assert set(fmt["json_schema"]["schema"]["properties"]) == {"sufficient", "missing"}


def test_client_points_at_the_entry_endpoint_without_a_real_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = LocalAdapter(ENTRY).client

    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9/v1"
    assert client.api_key == "not-needed"


def test_client_rejects_a_cloud_entry() -> None:
    entry = CloudModel(name="c", provider="anthropic", model="m")

    with pytest.raises(TypeError, match="not a local model"):
        _ = LocalAdapter(entry).client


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


@pytest.mark.parametrize(
    "text",
    ["not json", "Sure! Here is the JSON:\n```json\n{}\n```", ""],
)
def test_server_ignoring_the_schema_is_a_failure(text: str) -> None:
    adapter, _ = fake_adapter(text)

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert result.failure.raw_text == text


def test_missing_content_is_a_failure() -> None:
    adapter, _ = fake_adapter(None)

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert result.failure.raw_text == ""


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_unfinished_response_is_a_failure(finish_reason: str) -> None:
    adapter, _ = fake_adapter(
        '{"sufficient": true, "missing": []}', None, finish_reason
    )

    result = adapter.generate_structured("p", Verdict)

    assert result.output is None
    assert result.failure is not None
    assert finish_reason in result.failure.error


def test_missing_usage_counts_as_zero() -> None:
    adapter, _ = fake_adapter('{"sufficient": true, "missing": []}', usage=False)

    result = adapter.generate_structured("p", Verdict)

    assert result.ok
    assert result.usage == Usage(0, 0)


def test_cache_hit_makes_no_call(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    adapter, completions = fake_adapter(
        '{"sufficient": false, "missing": ["x"]}', cache
    )

    first = adapter.generate_structured("p", Verdict)
    second = adapter.generate_structured("p", Verdict)

    assert len(completions.calls) == 1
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

    # No client: a hit must not touch the server at all.
    fresh = LocalAdapter(ENTRY, ResponseCache(tmp_path))
    result = fresh.generate_structured("p", Verdict)

    assert result.cached
    assert result.output == Verdict(sufficient=True, missing=[])


def test_cached_schema_failure_is_still_a_failure(tmp_path: Path) -> None:
    adapter, completions = fake_adapter("{}", ResponseCache(tmp_path))

    adapter.generate_structured("p", Verdict)
    result = adapter.generate_structured("p", Verdict)

    assert len(completions.calls) == 1
    assert result.cached
    assert result.failure is not None
    assert result.failure.raw_text == "{}"


@pytest.mark.parametrize("provider", ["ollama", "vllm"])
def test_factory_builds_local_adapter_for_both_providers(
    provider: str, tmp_path: Path
) -> None:
    entry = ENTRY.model_copy(update={"provider": provider})

    adapter = make_adapter(entry, cache_dir=tmp_path)

    assert isinstance(adapter, LocalAdapter)
    assert adapter.entry is entry
    assert adapter.cache is not None
    assert adapter.cache.directory == tmp_path
