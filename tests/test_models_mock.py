import json
import socket
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from changesrequested.config import CloudModel, MockModel, read_config
from changesrequested.evals.cases import load_seeded_bugs
from changesrequested.evals.validate import validate_bugs_file
from changesrequested.models.base import Usage
from changesrequested.models.factory import make_adapter
from changesrequested.models.mock import LATENCY_S, MockAdapter, MockResponseError

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_REPO = FIXTURES / "smoke_repo"
SMOKE_DATA = FIXTURES / "smoke_data"
REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


class Verdict(BaseModel):
    sufficient: bool
    missing: list[str]


class Other(BaseModel):
    value: int


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the mock adapter must not open a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def mock_adapter(tmp_path: Path, responses: Any) -> MockAdapter:
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(responses))
    entry = MockModel(name="mock", provider="mock", model="mock-1", responses=path)
    adapter = make_adapter(entry, cache_dir=None)
    assert isinstance(adapter, MockAdapter)
    return adapter


def test_returns_validated_canned_output(tmp_path: Path) -> None:
    adapter = mock_adapter(tmp_path, {"Verdict": [{"sufficient": True, "missing": []}]})

    result = adapter.generate_structured("is it enough?", Verdict)

    assert result.ok
    assert result.output == Verdict(sufficient=True, missing=[])
    assert result.model == "mock-1"
    assert result.failure is None
    assert not result.cached


def test_usage_and_latency_are_deterministic(tmp_path: Path) -> None:
    adapter = mock_adapter(tmp_path, {"Verdict": [{"sufficient": True, "missing": []}]})

    first = adapter.generate_structured("x" * 400, Verdict)
    second = adapter.generate_structured("x" * 400, Verdict)

    assert first.usage == second.usage
    assert first.usage == Usage(tokens_in=100, tokens_out=first.usage.tokens_out)
    assert first.usage.tokens_out > 0
    assert first.latency_s == LATENCY_S


def test_sequence_advances_then_repeats_last(tmp_path: Path) -> None:
    adapter = mock_adapter(
        tmp_path,
        {
            "Verdict": [
                {"sufficient": False, "missing": ["callers"]},
                {"sufficient": True, "missing": []},
            ]
        },
    )

    outputs = [adapter.generate_structured("p", Verdict).output for _ in range(3)]

    assert [o.sufficient for o in outputs if o] == [False, True, True]


def test_responses_are_keyed_by_schema_name(tmp_path: Path) -> None:
    adapter = mock_adapter(
        tmp_path,
        {"Verdict": [{"sufficient": True, "missing": []}], "Other": [{"value": 7}]},
    )

    assert adapter.generate_structured("p", Other).output == Other(value=7)
    assert adapter.generate_structured("p", Verdict).ok


def test_first_matching_rule_answers(tmp_path: Path) -> None:
    adapter = mock_adapter(
        tmp_path,
        {
            "Other": [
                {"if_prompt_contains": "bug", "responses": [{"value": 1}]},
                {"responses": [{"value": 2}]},
            ]
        },
    )

    assert adapter.generate_structured("has a bug", Other).output == Other(value=1)
    assert adapter.generate_structured("clean", Other).output == Other(value=2)


def test_each_rule_keeps_its_own_sequence(tmp_path: Path) -> None:
    adapter = mock_adapter(
        tmp_path,
        {
            "Other": [
                {"if_prompt_contains": "a", "responses": [{"value": 1}, {"value": 2}]},
                {"responses": [{"value": 9}, {"value": 10}]},
            ]
        },
    )

    values = [
        adapter.generate_structured(p, Other).output.value  # type: ignore[union-attr]
        for p in ["a", "z", "a", "z"]
    ]

    assert values == [1, 9, 2, 10]


def test_string_response_is_sent_verbatim_and_can_fail_schema(tmp_path: Path) -> None:
    adapter = mock_adapter(tmp_path, {"Other": ["not json", '{"value": 3}']})

    bad = adapter.generate_structured("p", Other)
    good = adapter.generate_structured("p", Other)

    assert bad.output is None
    assert bad.failure is not None
    assert bad.failure.raw_text == "not json"
    assert good.output == Other(value=3)


def test_valid_json_with_wrong_fields_is_a_schema_failure(tmp_path: Path) -> None:
    adapter = mock_adapter(tmp_path, {"Other": [{"value": "seven"}]})

    result = adapter.generate_structured("p", Other)

    assert not result.ok
    assert result.failure is not None
    assert "value" in result.failure.error


def test_missing_schema_raises(tmp_path: Path) -> None:
    adapter = mock_adapter(tmp_path, {"Other": [{"value": 1}]})

    with pytest.raises(MockResponseError, match="Verdict"):
        adapter.generate_structured("p", Verdict)


def test_no_matching_rule_raises(tmp_path: Path) -> None:
    adapter = mock_adapter(
        tmp_path, {"Other": [{"if_prompt_contains": "bug", "responses": [1]}]}
    )

    with pytest.raises(MockResponseError, match="matches"):
        adapter.generate_structured("clean", Other)


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"Other": []}', '{"Other": [{"responses": []}]}'],
)
def test_malformed_responses_file_raises(tmp_path: Path, content: str) -> None:
    path = tmp_path / "responses.json"
    path.write_text(content)
    entry = MockModel(name="mock", provider="mock", model="mock-1", responses=path)

    with pytest.raises(MockResponseError):
        MockAdapter(entry)


def test_missing_responses_file_raises(tmp_path: Path) -> None:
    entry = MockModel(
        name="mock", provider="mock", model="m", responses=tmp_path / "nope.json"
    )

    with pytest.raises(MockResponseError, match="nope.json"):
        MockAdapter(entry)


def test_rejects_non_mock_entry() -> None:
    entry = CloudModel(name="c", provider="anthropic", model="m")

    with pytest.raises(TypeError, match="not a mock"):
        MockAdapter(entry)


def test_works_with_cache(tmp_path: Path) -> None:
    path = tmp_path / "responses.json"
    path.write_text(json.dumps({"Other": [{"value": 1}, {"value": 2}]}))
    entry = MockModel(name="mock", provider="mock", model="m", responses=path)
    adapter = make_adapter(entry, cache_dir=tmp_path / "cache")

    first = adapter.generate_structured("p", Other)
    again = adapter.generate_structured("p", Other)

    assert again.cached
    assert again.output == first.output == Other(value=1)


def test_test_config_selects_mock_and_it_is_always_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "name": "mock-main",
                        "provider": "mock",
                        "model": "mock-1",
                        "responses": str(SMOKE_DATA / "mock_responses.json"),
                    }
                ]
            }
        )
    )

    config = read_config(config_path)
    entry = config.get_model("mock-main")

    assert isinstance(entry, MockModel)
    assert config.available_models() == [entry]
    assert isinstance(make_adapter(entry, cache_dir=None), MockAdapter)


def test_committed_config_has_no_mock_entry() -> None:
    config = read_config(REPO_CONFIG)

    assert all(entry.provider != "mock" for entry in config.models)


def test_smoke_manifest_passes_validation() -> None:
    report = validate_bugs_file(SMOKE_DATA / "manifest.jsonl", SMOKE_REPO)

    assert report.failures == []
    bugs = load_seeded_bugs(SMOKE_DATA / "manifest.jsonl")
    assert [bug.is_clean for bug in bugs] == [False, True]
    assert bugs[0].needs_context


def test_smoke_responses_catch_only_the_seeded_bug(tmp_path: Path) -> None:
    class Finding(BaseModel):
        file: str
        line: int

    class Analysis(BaseModel):
        findings: list[Finding]

    entry = MockModel(
        name="mock",
        provider="mock",
        model="mock-1",
        responses=SMOKE_DATA / "mock_responses.json",
    )
    adapter = make_adapter(entry, cache_dir=None)
    bug, clean = load_seeded_bugs(SMOKE_DATA / "manifest.jsonl")
    bug_prompt = "\n".join(bug.edits[0].new)
    clean_prompt = "\n".join(clean.edits[0].new)

    caught = adapter.generate_structured(bug_prompt, Analysis).output
    quiet = adapter.generate_structured(clean_prompt, Analysis).output

    assert caught is not None and quiet is not None
    assert bug.location is not None
    start, end = bug.location.lines
    assert [(f.file, start <= f.line <= end) for f in caught.findings] == [
        (bug.location.file, True)
    ]
    assert quiet.findings == []
