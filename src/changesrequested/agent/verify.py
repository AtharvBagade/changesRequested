"""The deterministic citation check behind the `verify` node ("receipts").

A finding's citations are valid when:

- file: it is the path of a file in the diff or the file of a retrieved chunk
  (exact string match).
- line: it lies in a changed hunk's new-file range for that file
  (`new_start` to `new_start + new_count - 1`, plus the hunk's deletion
  anchors) or in a retrieved chunk's line range for that file.
- evidence: every evidence id is the id of a retrieved chunk. An empty list is
  valid, since the prompt allows it when the diff alone shows the problem.

A finding that fails any check is dropped, with every reason it failed.
"""

from dataclasses import dataclass

from changesrequested.agent.schemas import Finding
from changesrequested.agent.state import (
    CitationCounts,
    ContextChunk,
    DroppedFinding,
    DropReason,
    FileChange,
)


@dataclass(frozen=True)
class Citable:
    """What a finding may cite: files, line ranges per file, and chunk ids."""

    ranges: dict[str, list[tuple[int, int]]]  # file -> inclusive line ranges
    chunk_ids: frozenset[int]

    def has_line(self, file: str, line: int) -> bool:
        return any(lo <= line <= hi for lo, hi in self.ranges.get(file, []))


def citable(files: list[FileChange], chunks: list[ContextChunk]) -> Citable:
    ranges: dict[str, list[tuple[int, int]]] = {}
    for change in files:
        spans = ranges.setdefault(change.path, [])
        for hunk in change.hunks:
            if hunk.new_count > 0:
                spans.append((hunk.new_start, hunk.new_start + hunk.new_count - 1))
            spans += [(n, n) for n in hunk.deleted_at]
    for chunk in chunks:
        ranges.setdefault(chunk.file, []).append((chunk.start_line, chunk.end_line))
    return Citable(ranges, frozenset(c.chunk_id for c in chunks))


def drop_reasons(finding: Finding, allowed: Citable) -> list[DropReason]:
    reasons: list[DropReason] = []
    if finding.file not in allowed.ranges:
        reasons.append("bad_file")
    if not allowed.has_line(finding.file, finding.line):
        reasons.append("bad_line")
    if any(i not in allowed.chunk_ids for i in finding.evidence_chunk_ids):
        reasons.append("bad_evidence")
    return reasons


def verify_findings(
    findings: list[Finding], allowed: Citable
) -> tuple[list[Finding], list[DroppedFinding], CitationCounts]:
    """Split findings into kept and dropped, counting citations before dropping."""
    kept: list[Finding] = []
    dropped: list[DroppedFinding] = []
    counts = CitationCounts(findings=len(findings))
    for finding in findings:
        ids = finding.evidence_chunk_ids
        counts.files_checked += 1
        counts.files_valid += finding.file in allowed.ranges
        counts.lines_checked += 1
        counts.lines_valid += allowed.has_line(finding.file, finding.line)
        counts.evidence_checked += len(ids)
        counts.evidence_valid += sum(i in allowed.chunk_ids for i in ids)
        reasons = drop_reasons(finding, allowed)
        if reasons:
            dropped.append(DroppedFinding(finding=finding, reasons=reasons))
        else:
            kept.append(finding)
    return kept, dropped, counts
