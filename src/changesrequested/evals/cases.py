"""Typed records and loaders for retrieval cases and the seeded-bug manifest.

The formats are defined in docs/spec/data.md. Line numbers are 1-based and
always refer to the pinned checkout, before any edit is applied.
"""

import json
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)


class EvalDataError(Exception):
    """An eval data file is missing or has records that do not parse."""


def _repo_relative(file: str) -> str:
    parts = Path(file).parts
    if Path(file).is_absolute() or ".." in parts or not parts:
        raise ValueError("must be a path relative to the repo root")
    return file


RepoPath = Annotated[str, AfterValidator(_repo_relative)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Edit(_Record):
    """Replace the `old` lines starting at `line` with the `new` lines.

    `old: []` inserts before `line`; `new: []` deletes. Lines carry no newline.
    """

    file: RepoPath
    line: int = Field(ge=1)
    old: list[str]
    new: list[str]

    @field_validator("old", "new")
    @classmethod
    def _single_lines(cls, lines: list[str]) -> list[str]:
        if any("\n" in line or "\r" in line for line in lines):
            raise ValueError("each entry must be one line without a newline")
        return lines

    @model_validator(mode="after")
    def _changes_something(self) -> "Edit":
        if self.old == self.new:
            raise ValueError("edit changes nothing (old equals new)")
        return self


class LineRange(_Record):
    """An inclusive, 1-based line range in one file."""

    file: RepoPath
    lines: tuple[int, int]

    @field_validator("lines")
    @classmethod
    def _ordered(cls, lines: tuple[int, int]) -> tuple[int, int]:
        start, end = lines
        if start < 1 or end < start:
            raise ValueError("lines must be [start, end] with 1 <= start <= end")
        return lines


class Relevant(LineRange):
    symbol: str = Field(min_length=1)


class _CaseBase(_Record):
    id: str = Field(min_length=1)
    relevant: list[Relevant] = Field(min_length=1)
    notes: str = ""
    split: Literal["tuning", "heldout"]


class DiffCase(_CaseBase):
    kind: Literal["diff"]
    edits: list[Edit] = Field(min_length=1)


class QuestionCase(_CaseBase):
    kind: Literal["question"]
    query: str = Field(min_length=1)


RetrievalCase = Annotated[DiffCase | QuestionCase, Field(discriminator="kind")]


class SeededBug(_Record):
    """A seeded bug, or a clean diff when `bug_type` and `location` are null."""

    id: str = Field(min_length=1)
    edits: list[Edit] = Field(min_length=1)
    bug_type: str | None = Field(min_length=1)
    location: LineRange | None
    needs_context: bool
    context_symbols: list[str] = Field(default_factory=list)
    description: str = Field(min_length=1)

    @property
    def is_clean(self) -> bool:
        return self.bug_type is None

    @model_validator(mode="after")
    def _clean_is_consistent(self) -> "SeededBug":
        if (self.bug_type is None) != (self.location is None):
            raise ValueError("bug_type and location must both be set or both be null")
        if self.is_clean and (self.needs_context or self.context_symbols):
            raise ValueError(
                "a clean diff must have needs_context false and no context_symbols"
            )
        return self


T = TypeVar("T")
Failures = list[tuple[str, str]]  # (case id or "line N", message)

_CASE_ADAPTER: TypeAdapter[DiffCase | QuestionCase] = TypeAdapter(RetrievalCase)
_BUG_ADAPTER: TypeAdapter[SeededBug] = TypeAdapter(SeededBug)


def _parse_jsonl(path: Path, adapter: TypeAdapter[T]) -> tuple[list[T], Failures]:
    try:
        text = path.read_text()
    except OSError as exc:
        raise EvalDataError(f"cannot read {path}: {exc}") from None

    records: list[T] = []
    failures: Failures = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        label = f"line {number}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append((label, f"invalid JSON: {exc.msg}"))
            continue
        if isinstance(raw, dict) and isinstance(raw.get("id"), str):
            label = raw["id"]
        try:
            record = adapter.validate_python(raw)
        except ValidationError as exc:
            failures.extend((label, _error_line(error, raw)) for error in exc.errors())
            continue
        if label in seen:
            failures.append((label, f"duplicate id (line {number})"))
            continue
        seen.add(label)
        records.append(record)
    return records, failures


def parse_retrieval_cases(path: Path) -> tuple[list[DiffCase | QuestionCase], Failures]:
    """Every case that parses, and an (id, message) pair for each that does not."""
    return _parse_jsonl(path, _CASE_ADAPTER)


def parse_seeded_bugs(path: Path) -> tuple[list[SeededBug], Failures]:
    """Every entry that parses, and an (id, message) pair for each that does not."""
    return _parse_jsonl(path, _BUG_ADAPTER)


def load_retrieval_cases(path: Path) -> list[DiffCase | QuestionCase]:
    """Load evals/retrieval_cases.jsonl, or raise EvalDataError."""
    return _strict(path, *parse_retrieval_cases(path))


def load_seeded_bugs(path: Path) -> list[SeededBug]:
    """Load evals/seeded_bugs/manifest.jsonl, or raise EvalDataError."""
    return _strict(path, *parse_seeded_bugs(path))


def _strict(path: Path, records: list[T], failures: Failures) -> list[T]:
    if failures:
        listed = "\n".join(f"  {label}: {message}" for label, message in failures)
        raise EvalDataError(f"{path} has invalid records:\n{listed}")
    return records


def _error_line(error: dict, raw: object) -> str:
    loc = list(error["loc"])
    # Pydantic puts the discriminator value first for a retrieval case; drop it.
    if loc and isinstance(raw, dict) and loc[0] == raw.get("kind"):
        loc = loc[1:]
    where = ".".join(str(part) for part in loc)
    return f"{where}: {error['msg']}" if where else error["msg"]
