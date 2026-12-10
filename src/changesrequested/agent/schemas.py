"""Structured outputs a model returns. The mock keys its answers by class name.

`ContextGrade` is `grade_context`'s output, `RewrittenQueries` is
`rewrite_query`'s and `Analysis` is `analyze`'s.
"""

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["low", "medium", "high"]


class Finding(BaseModel):
    """One review comment, grounded in the diff and the retrieved chunks."""

    file: str = Field(description="Repo-relative path of the file the finding is in")
    line: int = Field(description="Line number in the changed (new) version of file")
    severity: Severity
    claim: str = Field(description="What is wrong and why, in one or two sentences")
    evidence_chunk_ids: list[int] = Field(
        description="Ids of the context chunks that support the claim"
    )
    suggested_test: str = Field(description="A test that would catch the problem")


class Analysis(BaseModel):
    """The `analyze` node's answer: every finding, or none for a clean diff."""

    findings: list[Finding]


class ContextGrade(BaseModel):
    """The `grade_context` node's answer: is the context enough to review?"""

    sufficient: bool = Field(
        description="True if the context is enough to judge whether the change is correct"
    )
    missing: list[str] = Field(
        description="What the context lacks, one item each; empty when sufficient"
    )


class RewrittenQueries(BaseModel):
    """The `rewrite_query` node's answer: search queries for what is missing."""

    queries: list[str] = Field(
        description="Code search queries, one per missing item, for the next retrieval"
    )
