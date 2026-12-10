"""Structured outputs a model returns. The mock keys its answers by class name.

`Analysis` is the `analyze` node's output. `ContextGrade` and
`RewrittenQueries` (CR-19) are not defined yet; the smoke fixture's canned
answers for them assume `{"sufficient", "missing"}` and `{"queries"}`.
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
