"""Rebuild a unified diff from stored edits at a repo checkout.

Eval data stores only changed lines (docs/adr/0001). By default each edit
becomes one zero-context hunk, which `git apply --unidiff-zero` accepts. With
`context`, surrounding lines are read from the checkout, never stored.
"""

from collections.abc import Sequence
from pathlib import Path

from changesrequested.evals.cases import Edit


class EditError(Exception):
    """Edits do not fit the checkout they are built against."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def read_lines(repo: Path, file: str) -> list[str] | None:
    """The file's lines without newlines, or None if it is not a file in repo."""
    path = repo / file
    if not path.is_file():
        return None
    # Split on "\n" only: str.splitlines also breaks on form feeds and similar.
    lines = path.read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def check_edits(repo: Path, edits: Sequence[Edit]) -> list[str]:
    """Every reason the edits cannot be applied to repo; empty if they can."""
    problems: list[str] = []
    for file, file_edits in _by_file(edits).items():
        problems.extend(_check_file(repo, file, file_edits))
    return problems


def build_diff(repo: Path, edits: Sequence[Edit], context: int = 0) -> str:
    """A unified diff applying edits to repo, or raise EditError.

    `context` adds up to that many unchanged lines around each hunk, read from
    the checkout, so a reviewer sees a normal diff. Hunks whose context would
    touch or overlap merge into one. The default 0 gives zero-context hunks
    for `git apply --unidiff-zero`.
    """
    if context < 0:
        raise ValueError(f"context must not be negative, got {context}")
    problems = check_edits(repo, edits)
    if problems:
        raise EditError(problems)
    return "".join(
        _file_diff(repo, file, file_edits, context)
        for file, file_edits in _by_file(edits).items()
    )


def _by_file(edits: Sequence[Edit]) -> dict[str, list[Edit]]:
    """Edits grouped by file in first-seen order, each group sorted by line."""
    grouped: dict[str, list[Edit]] = {}
    for edit in edits:
        grouped.setdefault(edit.file, []).append(edit)
    return {
        file: sorted(group, key=lambda e: e.line) for file, group in grouped.items()
    }


def _check_file(repo: Path, file: str, edits: list[Edit]) -> list[str]:
    lines = read_lines(repo, file)
    if lines is None:
        return [f"{file}: file not found"]
    text = (repo / file).read_text(encoding="utf-8")
    no_final_newline = bool(text) and not text.endswith("\n")

    problems: list[str] = []
    previous_line = 0  # start line of the previous edit
    previous_end = 0  # last old line touched by the previous edit
    for edit in edits:
        where = f"{file}:{edit.line}"
        end = edit.line + len(edit.old) - 1
        if edit.line > len(lines) + 1 or end > len(lines):
            problems.append(f"{where}: beyond end of file ({len(lines)} lines)")
            continue
        if edit.line <= previous_end or edit.line == previous_line:
            problems.append(f"{where}: overlaps the previous edit in this file")
            continue
        actual = lines[edit.line - 1 : end]
        if actual != edit.old:
            problems.append(f"{where}: old lines do not match the checkout")
            continue
        if no_final_newline and end >= len(lines):
            problems.append(f"{where}: touches the end of a file with no final newline")
            continue
        previous_line, previous_end = edit.line, end
    return problems


def _file_diff(repo: Path, file: str, edits: list[Edit], context: int) -> str:
    lines = read_lines(repo, file) or []
    text = (repo / file).read_text(encoding="utf-8")
    no_final_newline = bool(text) and not text.endswith("\n")

    out = [f"diff --git a/{file} b/{file}\n", f"--- a/{file}\n", f"+++ b/{file}\n"]
    offset = 0  # new-file line minus old-file line, from earlier hunks
    for group in _hunk_groups(edits, context):
        body: list[str] = []
        first = group[0].line
        lead = min(context, first - 1)
        body.extend(f" {line}" for line in lines[first - 1 - lead : first - 1])
        previous_end = None
        for edit in group:
            if previous_end is not None:  # unchanged lines between merged edits
                body.extend(f" {line}" for line in lines[previous_end : edit.line - 1])
            body.extend(f"-{line}" for line in edit.old)
            body.extend(f"+{line}" for line in edit.new)
            previous_end = _old_end(edit)
        assert previous_end is not None
        trail = min(context, len(lines) - previous_end)
        body.extend(f" {line}" for line in lines[previous_end : previous_end + trail])
        if no_final_newline and trail and previous_end + trail == len(lines):
            body.append("\\ No newline at end of file")

        old_count = sum(1 for line in body if line[0] in " -")
        new_count = sum(1 for line in body if line[0] in " +")
        old_first = first - lead
        old_start = old_first if old_count else old_first - 1
        new_start = old_first + offset if new_count else old_first - 1 + offset
        out.append(
            f"@@ -{_range(old_start, old_count)} +{_range(new_start, new_count)} @@\n"
        )
        out.extend(f"{line}\n" for line in body)
        offset += new_count - old_count
    return "".join(out)


def _old_end(edit: Edit) -> int:
    """Last old line the edit replaces; for an insertion, the line before it."""
    return edit.line + len(edit.old) - 1


def _hunk_groups(edits: list[Edit], context: int) -> list[list[Edit]]:
    """Edits split into hunks. With context, edits whose context would touch or
    overlap share one hunk, so `git apply` sees no overlapping hunks."""
    groups: list[list[Edit]] = []
    for edit in edits:
        if groups and context > 0:
            gap = edit.line - 1 - _old_end(groups[-1][-1])  # unchanged lines between
            if gap <= 2 * context:
                groups[-1].append(edit)
                continue
        groups.append([edit])
    return groups


def _range(start: int, count: int) -> str:
    return str(start) if count == 1 else f"{start},{count}"
