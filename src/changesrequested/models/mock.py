"""Mock model adapter for tests and CI. Returns canned text, never calls out.

The canned text goes through the same validation as a real model's, so a test
can exercise schema failures and repair. The entry's `responses` file is JSON
keyed by schema class name. Each value is a list of rules:

    {"Verdict": [
        {"if_prompt_contains": "late_fee", "responses": [{"ok": false}, {"ok": true}]},
        {"responses": [{"ok": true}]}
    ]}

The first rule whose `if_prompt_contains` is in the prompt (or that has none)
answers. Each rule returns its responses in order, one per call, and repeats
the last one after that. A response that is a JSON object or list is sent as
JSON text; a string is sent verbatim, so `"not json"` forces a schema failure.
A plain list instead of rules is shorthand for one rule with no condition.

Usage is a fixed function of the text lengths and latency is a constant, so
results lines have plausible, reproducible fields. With a cache, a hit returns
the cached text and does not advance a rule's sequence.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from changesrequested.config import AnyModel, MockModel
from changesrequested.models.base import BaseAdapter, RawCompletion, Usage
from changesrequested.models.cache import ResponseCache

LATENCY_S = 0.001
CHARS_PER_TOKEN = 4


class MockResponseError(Exception):
    """The canned-responses file is unreadable, malformed, or has no answer."""


@dataclass
class _Rule:
    responses: list[str]
    contains: str | None = None
    calls: int = field(default=0)

    def matches(self, prompt: str) -> bool:
        return self.contains is None or self.contains in prompt

    def next_text(self) -> str:
        text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return text


class MockAdapter(BaseAdapter):
    def __init__(self, entry: AnyModel, cache: ResponseCache | None = None) -> None:
        super().__init__(entry, cache)
        if not isinstance(entry, MockModel):
            raise TypeError(f"'{entry.name}' is not a mock model entry")
        self._rules = load_responses(entry.responses)

    def _complete(self, prompt: str, schema: type[BaseModel]) -> RawCompletion:
        rules = self._rules.get(schema.__name__)
        if rules is None:
            raise MockResponseError(f"no canned response for schema {schema.__name__}")
        for rule in rules:
            if rule.matches(prompt):
                text = rule.next_text()
                return RawCompletion(
                    text=text,
                    usage=Usage(tokens_in=_tokens(prompt), tokens_out=_tokens(text)),
                    latency_s=LATENCY_S,
                )
        raise MockResponseError(
            f"no canned {schema.__name__} response matches the prompt"
        )


def load_responses(path: Path) -> dict[str, list[_Rule]]:
    """Parse a canned-responses file into rules per schema name."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise MockResponseError(f"cannot read mock responses {path}: {exc}") from None
    if not isinstance(data, dict):
        raise MockResponseError(f"{path}: must map schema names to responses")
    return {name: _parse_rules(path, name, value) for name, value in data.items()}


def _parse_rules(path: Path, name: str, value: Any) -> list[_Rule]:
    if not isinstance(value, list) or not value:
        raise MockResponseError(f"{path}: {name} must be a non-empty list")
    if not all(isinstance(item, dict) and "responses" in item for item in value):
        value = [{"responses": value}]  # shorthand: one unconditional sequence
    rules = []
    for item in value:
        responses = item["responses"]
        contains = item.get("if_prompt_contains")
        if not isinstance(responses, list) or not responses:
            raise MockResponseError(
                f"{path}: {name} responses must be a non-empty list"
            )
        if contains is not None and not isinstance(contains, str):
            raise MockResponseError(f"{path}: {name} if_prompt_contains must be text")
        rules.append(_Rule([_as_text(r) for r in responses], contains))
    return rules


def _as_text(response: Any) -> str:
    return response if isinstance(response, str) else json.dumps(response)


def _tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)
