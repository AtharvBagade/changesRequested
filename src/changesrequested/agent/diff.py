"""Parse a unified diff and find the symbols it changes, without a model.

Changed symbols come from the changed file as it is after the diff: the
pre-change file is read from the repo checkout and the hunks are applied in
memory (nothing is written), then `ast` parses the result. A symbol is a
function, method or class directly in a module or class body, qualified like
the AST chunker (`Cls.method`). Each changed line is credited to the innermost
symbol whose span (decorators included) contains it, so editing a method marks
the method, not its class.
"""

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from changesrequested.agent.state import ChangedSymbol, FileChange, Hunk

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DEV_NULL = "/dev/null"


class DiffError(Exception):
    """The text is not a unified diff chreq can read."""


@dataclass
class _RawFile:
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk] = field(default_factory=list)


def parse_diff(diff: str, repo: Path) -> list[FileChange]:
    """Files, hunks and changed symbols of a unified diff against repo."""
    return [_file_change(raw, repo) for raw in parse_unified_diff(diff)]


def parse_unified_diff(diff: str) -> list[_RawFile]:
    """The files and hunks of a unified diff (git or plain `diff -u`)."""
    files: list[_RawFile] = []
    lines = diff.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        ):
            files.append(_RawFile(_path(line[4:]), _path(lines[i + 1][4:])))
            i += 2
        elif line.startswith("@@"):
            if not files:
                raise DiffError(f"hunk before any file header: {line}")
            hunk, i = _read_hunk(lines, i)
            files[-1].hunks.append(hunk)
        else:
            i += 1  # `diff --git`, `index`, mode lines and anything else
    if not files:
        raise DiffError("no file headers (--- / +++) found")
    return files


def _path(header: str) -> str | None:
    path = header.split("\t", 1)[0].strip()
    if path == _DEV_NULL:
        return None
    return path[2:] if path[:2] in ("a/", "b/") else path


def _read_hunk(lines: list[str], i: int) -> tuple[Hunk, int]:
    match = _HUNK_HEADER.match(lines[i])
    if match is None:
        raise DiffError(f"bad hunk header: {lines[i]}")
    old_start, new_start = int(match[1]), int(match[3])
    old_count = int(match[2]) if match[2] is not None else 1
    new_count = int(match[4]) if match[4] is not None else 1

    body: list[str] = []
    old_left, new_left = old_count, new_count
    i += 1
    # Count lines rather than look for the next header: a removed line can
    # itself start with "--".
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i] or " "  # some tools strip the space of blank context
        tag = line[0]
        if tag == "\\":  # "\ No newline at end of file"
            i += 1
            continue
        if tag not in " -+":
            raise DiffError(f"hunk at line {new_start} ends early: {line!r}")
        old_left -= tag in " -"
        new_left -= tag in " +"
        body.append(line)
        i += 1
    while i < len(lines) and lines[i].startswith("\\"):
        i += 1

    added, deleted_at = _changed_lines(body, new_start, new_count)
    hunk = Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        lines=body,
        added=added,
        deleted_at=deleted_at,
    )
    return hunk, i


def _changed_lines(
    body: list[str], new_start: int, new_count: int
) -> tuple[list[int], list[int]]:
    """New-file numbers of added lines, and the anchor of each pure deletion."""
    added: list[int] = []
    deleted_at: list[int] = []
    line_no = new_start if new_count else new_start + 1  # next new-file line
    for k, line in enumerate(body):
        tag = line[0]
        if tag == "+":
            added.append(line_no)
        if tag in " +":
            line_no += 1
        # A run of "-" lines followed by "+" lines is a replacement, already
        # covered by the added lines; only a pure deletion needs an anchor.
        pure_deletion_ends = k + 1 == len(body) or body[k + 1][0] == " "
        if tag == "-" and pure_deletion_ends:
            deleted_at.append(max(1, line_no - 1))
    return added, deleted_at


def _file_change(raw: _RawFile, repo: Path) -> FileChange:
    if raw.new_path is None:
        status, path = "deleted", raw.old_path or ""
    elif raw.old_path is None:
        status, path = "added", raw.new_path
    else:
        status, path = "modified", raw.new_path

    new_text = None
    if status == "added":
        new_text = apply_hunks([], raw.hunks)
    elif status == "modified":
        old_file = repo / (raw.old_path or path)
        if old_file.is_file():
            old_lines = old_file.read_text(encoding="utf-8").split("\n")
            if old_lines and old_lines[-1] == "":
                old_lines.pop()
            new_text = apply_hunks(old_lines, raw.hunks)

    symbols: list[ChangedSymbol] | None = None
    if new_text is not None and path.endswith(".py"):
        changed = sorted({n for hunk in raw.hunks for n in hunk.changed_lines})
        symbols = changed_symbols(path, new_text, changed)
    return FileChange(
        path=path,
        status=status,
        hunks=raw.hunks,
        parsed=symbols is not None,
        symbols=symbols or [],
    )


def apply_hunks(old_lines: list[str], hunks: list[Hunk]) -> str | None:
    """The file after the hunks, or None if a hunk does not match old_lines."""
    out: list[str] = []
    pos = 0  # index of the next unread old line
    for hunk in hunks:
        start = hunk.old_start - 1 if hunk.old_count else hunk.old_start
        if start < pos or start > len(old_lines):
            return None
        out.extend(old_lines[pos:start])
        pos = start
        for line in hunk.lines:
            tag, text = line[0], line[1:]
            if tag in " -":
                if pos >= len(old_lines) or old_lines[pos] != text:
                    return None
                pos += 1
            if tag in " +":
                out.append(text)
    out.extend(old_lines[pos:])
    return "\n".join(out) + "\n"


def changed_symbols(
    path: str, text: str, changed: list[int]
) -> list[ChangedSymbol] | None:
    """Innermost symbols containing a changed line, in file order.

    None if text does not parse.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    lines = text.split("\n")
    symbols = list(_symbols(tree.body, prefix=""))
    found: dict[str, ChangedSymbol] = {}
    for line in changed:
        containing = [s for s in symbols if s[1] <= line <= s[2]]
        if not containing:
            continue
        name, start, end, node = min(containing, key=lambda s: s[2] - s[1])
        if name not in found:
            found[name] = _symbol(path, name, start, end, node, lines)
    return sorted(found.values(), key=lambda s: s.start_line)


_Def = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _symbols(body: list[ast.stmt], prefix: str):
    """(qualified name, start, end, node) for defs in a module or class body."""
    for node in body:
        if isinstance(node, _Def):
            name = f"{prefix}{node.name}"
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            yield name, start, node.end_lineno or node.lineno, node
            if isinstance(node, ast.ClassDef):
                yield from _symbols(node.body, prefix=f"{name}.")


def _symbol(
    path: str, name: str, start: int, end: int, node: _Def, lines: list[str]
) -> ChangedSymbol:
    first_body = node.body[0]
    body_start = min(
        [first_body.lineno]
        + [d.lineno for d in getattr(first_body, "decorator_list", [])]
    )
    signature_end = body_start - 1 if body_start > node.lineno else node.lineno
    signature = "\n".join(lines[node.lineno - 1 : signature_end]).strip()
    return ChangedSymbol(
        file=path,
        name=name,
        kind="class" if isinstance(node, ast.ClassDef) else "function",
        start_line=start,
        end_line=end,
        signature=signature,
        docstring=ast.get_docstring(node),
    )
