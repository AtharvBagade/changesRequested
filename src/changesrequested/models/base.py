"""The model adapter protocol, its result type, and the shared call path.

Every model call goes through `ModelAdapter.generate_structured(prompt, schema)`.
A provider adapter subclasses `BaseAdapter` and implements only `_complete`,
which returns the model's raw text. `BaseAdapter` adds the on-disk cache and
validates the text against the Pydantic schema, so caching and schema-failure
reporting behave the same for every provider.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from changesrequested.config import CloudModel, LocalModel

if TYPE_CHECKING:
    from changesrequested.models.cache import ResponseCache

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass(frozen=True)
class RawCompletion:
    """What a provider returned, before validation. This is what gets cached.

    `error` is set when the call finished but produced no usable text, such as
    a refusal or hitting the output token limit.
    """

    text: str
    usage: Usage
    latency_s: float
    error: str | None = None


@dataclass(frozen=True)
class SchemaFailure:
    """Why the output is None: the raw text and the validation error.

    Enough for one repair attempt that shows the model its error.
    """

    raw_text: str
    error: str


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    """A validated object, or None with a `failure`, plus usage and latency.

    On a cache hit, `usage` and `latency_s` are those of the original call and
    `cached` is True.
    """

    output: T | None
    usage: Usage
    latency_s: float
    model: str
    failure: SchemaFailure | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.output is not None


class ModelAdapter(Protocol):
    """One model entry from config.yaml, callable with a prompt and a schema."""

    entry: CloudModel | LocalModel

    def generate_structured(self, prompt: str, schema: type[T]) -> StructuredResult[T]:
        """Return a validated `schema` instance. Never raises on bad output."""
        ...


class BaseAdapter(ABC):
    """Cache lookup, provider call, cache store, then validation."""

    def __init__(
        self, entry: CloudModel | LocalModel, cache: "ResponseCache | None" = None
    ) -> None:
        self.entry = entry
        self.cache = cache

    @abstractmethod
    def _complete(self, prompt: str, schema: type[BaseModel]) -> RawCompletion:
        """Call the model once, asking for JSON that matches `schema`.

        Use temperature 0, or the lowest the provider allows. API and network
        errors may raise; a finished call with unusable output sets `error`.
        """

    def generate_structured(self, prompt: str, schema: type[T]) -> StructuredResult[T]:
        key = None
        raw = None
        if self.cache is not None:
            key = self.cache.key(prompt, schema, self.entry)
            raw = self.cache.get(key)
        cached = raw is not None
        if raw is None:
            raw = self._complete(prompt, schema)
            if self.cache is not None and key is not None:
                self.cache.put(key, raw)
        return validate(raw, schema, model=self.entry.model, cached=cached)


def validate(
    raw: RawCompletion, schema: type[T], *, model: str, cached: bool = False
) -> StructuredResult[T]:
    """Turn a raw completion into a result. Schema failures are returned."""
    output: T | None = None
    failure: SchemaFailure | None = None
    if raw.error is not None:
        failure = SchemaFailure(raw_text=raw.text, error=raw.error)
    else:
        try:
            output = schema.model_validate_json(raw.text)
        except ValidationError as exc:
            failure = SchemaFailure(raw_text=raw.text, error=str(exc))
    return StructuredResult(
        output=output,
        usage=raw.usage,
        latency_s=raw.latency_s,
        model=model,
        failure=failure,
        cached=cached,
    )
