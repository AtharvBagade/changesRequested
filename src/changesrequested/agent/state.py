"""The review state passed between graph nodes.

Nodes return only the fields they change. Every field overwrites on update
(no reducers), so a node that adds to a list returns the whole new list.
"""

from typing import Literal

from pydantic import BaseModel, Field

from changesrequested.agent.schemas import Finding


class Hunk(BaseModel):
    """One `@@` hunk of a unified diff, with its changed line numbers."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]  # the hunk body, each line with its " ", "-" or "+" prefix
    added: list[int]  # new-file line numbers of "+" lines
    # New-file line just before each run of "-" lines (at least 1), so a pure
    # deletion still points at a place in the changed file.
    deleted_at: list[int]

    @property
    def changed_lines(self) -> list[int]:
        return sorted(set(self.added) | set(self.deleted_at))


class ChangedSymbol(BaseModel):
    """A function, method or class whose span in the changed file was touched."""

    file: str
    name: str  # qualified like the AST chunker: `Cls.method`
    kind: Literal["function", "class"]
    start_line: int  # decorators included
    end_line: int
    signature: str
    docstring: str | None


class FileChange(BaseModel):
    """What `parse_diff` found for one file of the diff."""

    path: str  # repo-relative, the new path (old path for a deleted file)
    status: Literal["modified", "added", "deleted"]
    hunks: list[Hunk]
    # False when the changed file could not be rebuilt or parsed with `ast`;
    # files and hunks are still recorded, but `symbols` is empty.
    parsed: bool
    symbols: list[ChangedSymbol]


class Query(BaseModel):
    text: str
    source: str  # the changed symbol (`file::name`) or hunk (`file:line`) it is for


class ContextChunk(BaseModel):
    """An index chunk chosen as context for the model, labeled by its id."""

    chunk_id: int
    file: str
    symbol: str | None
    start_line: int
    end_line: int
    text: str
    reason: Literal["query", "linked_test"]
    tokens: int  # estimated, see nodes.estimate_tokens


class NodeUsage(BaseModel):
    node: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cached: bool = False


DropReason = Literal["bad_file", "bad_line", "bad_evidence"]


class DroppedFinding(BaseModel):
    """A finding the verifier removed, with every check it failed."""

    finding: Finding
    reasons: list[DropReason]


class CitationCounts(BaseModel):
    """Citations checked by `verify`, counted before anything is dropped.

    Each finding cites one file and one line; every listed evidence id counts.
    Citation validity (evals.md) is valid / checked over all three.
    """

    findings: int = 0
    files_checked: int = 0
    files_valid: int = 0
    lines_checked: int = 0
    lines_valid: int = 0
    evidence_checked: int = 0
    evidence_valid: int = 0


class ReviewState(BaseModel):
    diff: str
    index_id: str  # `<repo name>/<chunker>`, the index under indexes/
    files: list[FileChange] = Field(default_factory=list)
    queries: list[Query] = Field(default_factory=list)
    chunks: list[ContextChunk] = Field(default_factory=list)
    attempts: int = 0  # retrieval rounds run, capped by settings.max_attempts
    # Set by grade_context; None until graded or when grading failed.
    sufficient: bool | None = None
    missing: list[str] = Field(default_factory=list)  # grade_context's list
    findings: list[Finding] = Field(default_factory=list)
    dropped_findings: list[DroppedFinding] = Field(default_factory=list)
    citations: CitationCounts = Field(default_factory=CitationCounts)
    # analyze's first output failed validation (counted even if repaired)
    schema_fail: bool = False
    repaired: bool = False  # the one repair attempt produced valid output
    fallback: bool = False  # repair also failed; analyze returned no findings
    errors: list[str] = Field(default_factory=list)
    usage: list[NodeUsage] = Field(default_factory=list)  # one entry per node run
    report: str = ""  # set by render
