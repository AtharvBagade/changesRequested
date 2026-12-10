"""Code-aware chunker: one chunk per function, method and class, via stdlib ast.

Every chunk text starts with a header line naming the file, the qualified
symbol and the symbol's line span, so the embedding sees where the code lives:

    # file: pkg/auth.py | symbol: TokenCache.refresh | lines 88-131

Chunk.start_line and Chunk.end_line give the lines whose text is in the chunk
verbatim. Files that do not parse fall back to the naive chunker.
"""

import ast
import re
from pathlib import PurePosixPath

from changesrequested.config import Settings
from changesrequested.indexing.chunkers.naive import chunk_naive
from changesrequested.indexing.store import Chunk

MODULE_SYMBOL = "<module>"
HEADER_PREFIX = "# file: "

_Def = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")


def chunk_ast(path: str, text: str, settings: Settings) -> list[Chunk]:
    """Split one Python file into module, class, function and method chunks.

    Functions and module-level runs longer than naive_chunk_lines are split
    on blank lines into parts of at most that many lines, each part keeping
    the symbol's header. A file that fails to parse is chunked naively.
    """
    max_lines = settings.naive_chunk_lines
    if max_lines < 1:
        raise ValueError(f"need naive_chunk_lines >= 1, got {max_lines}")
    if not text.strip():
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return chunk_naive(path, text, settings)
    lines = _LINE.findall(text)
    chunks = _module_chunks(path, tree.body, lines, max_lines)
    chunks += _def_chunks(path, tree.body, "", lines, max_lines)
    return sorted(chunks, key=lambda c: (c.start_line, c.end_line))


def header(path: str, symbol: str, start: int, end: int) -> str:
    return f"{HEADER_PREFIX}{path} | symbol: {symbol} | lines {start}-{end}\n"


def _start(node: ast.stmt) -> int:
    """First line of a statement, counting decorators."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno] + [d.lineno for d in decorators])


def _end(node: ast.stmt) -> int:
    return node.end_lineno or node.lineno


def _module_chunks(
    path: str, body: list[ast.stmt], lines: list[str], max_lines: int
) -> list[Chunk]:
    """One chunk per contiguous run of top-level statements that are not defs.

    The first run normally holds the docstring and imports. Later runs hold
    constants or a __main__ block, so no top-level code is left unindexed.
    """
    runs: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None
    for node in body:
        if isinstance(node, _Def):
            if current:
                runs.append(current)
            current = None
        elif current is None:
            current = (_start(node), _end(node))
        else:
            current = (current[0], _end(node))
    if current:
        runs.append(current)
    chunks = []
    for start, end in runs:
        chunks += _verbatim(path, MODULE_SYMBOL, start, end, lines, max_lines)
    return chunks


def _def_chunks(
    path: str, body: list[ast.stmt], prefix: str, lines: list[str], max_lines: int
) -> list[Chunk]:
    """Chunks for the functions and classes defined directly in body."""
    chunks = []
    for node in body:
        if not isinstance(node, _Def):
            continue
        symbol = prefix + node.name
        if isinstance(node, ast.ClassDef):
            chunks.append(_class_chunk(path, symbol, node, lines))
            chunks += _def_chunks(path, node.body, symbol + ".", lines, max_lines)
        else:
            start, end = _start(node), _end(node)
            chunks += _verbatim(path, symbol, start, end, lines, max_lines)
    return chunks


def _verbatim(
    path: str, symbol: str, start: int, end: int, lines: list[str], max_lines: int
) -> list[Chunk]:
    """The source lines start..end, split into parts if oversized."""
    head = header(path, symbol, start, end)
    return [
        Chunk(path, symbol, a, b, head + "".join(lines[a - 1 : b]))
        for a, b in _split(start, end, lines, max_lines)
    ]


def _split(
    start: int, end: int, lines: list[str], max_lines: int
) -> list[tuple[int, int]]:
    """Pack blank-line-separated blocks into parts of at most max_lines lines.

    A single block longer than max_lines is cut every max_lines lines.
    Trailing blank lines are trimmed from each part's range.
    """
    if end - start + 1 <= max_lines:
        return [(start, end)]
    blocks: list[tuple[int, int]] = []
    block_start = start
    for number in range(start, end + 1):
        if number == end or not lines[number - 1].strip():
            blocks.append((block_start, number))
            block_start = number + 1
    parts: list[tuple[int, int]] = []
    for a, b in blocks:
        for piece_start in range(a, b + 1, max_lines):
            piece_end = min(piece_start + max_lines - 1, b)
            if parts and piece_end - parts[-1][0] + 1 <= max_lines:
                parts[-1] = (parts[-1][0], piece_end)
            else:
                parts.append((piece_start, piece_end))
    trimmed = [_trim(a, b, lines) for a, b in parts]
    return [(a, b) for a, b in trimmed if lines[b - 1].strip()]


def _trim(start: int, end: int, lines: list[str]) -> tuple[int, int]:
    while end > start and not lines[end - 1].strip():
        end -= 1
    return start, end


def _class_chunk(path: str, symbol: str, node: ast.ClassDef, lines: list[str]) -> Chunk:
    """The class header, docstring and class-level statements, with every
    method and nested class reduced to its signature.

    The line range covers only the lines kept verbatim from the class itself
    (header, docstring, attributes), not the method bodies, so retrieving the
    outline is not credited as a hit on a method in Study A.
    """
    start, end = _start(node), _end(node)
    elided: dict[int, int] = {}  # first elided line -> last elided line
    own_end = _signature_end(node)
    for child in node.body:
        if isinstance(child, _Def):
            body_start = _signature_end(child) + 1
            if body_start <= _end(child):
                elided[body_start] = _end(child)
        else:
            own_end = max(own_end, _end(child))
    out = []
    number = start
    while number <= end:
        if number in elided:
            body = lines[number - 1]
            indent = body[: len(body) - len(body.lstrip())]
            out.append(f"{indent}...\n")
            number = elided[number] + 1
        else:
            out.append(lines[number - 1])
            number += 1
    text = header(path, symbol, start, end) + "".join(out)
    return Chunk(path, symbol, start, own_end, text)


def _signature_end(node: _Def) -> int:
    """Last line of a def or class statement before its body."""
    first = node.body[0]
    first_line = _start(first)
    return first_line - 1 if first_line > node.lineno else node.lineno


def linked_tests(chunks: list[Chunk], chunk: Chunk) -> list[Chunk]:
    """Test chunks linked to chunk by the naming heuristic.

    A symbol `foo` (the last part of `Cls.foo`) in `pkg/a.py` links to the
    chunks of any `test_a.py` that mention `foo` as a whole word, skipping
    their module chunks (imports are not tests). Computed at read time over
    an index's chunks, so the store needs no extra column.
    """
    if chunk.symbol in (None, MODULE_SYMBOL):
        return []
    name = chunk.symbol.rsplit(".", 1)[-1]
    # A private module `pkg/_a.py` is usually tested in `test_a.py`.
    test_file = f"test_{PurePosixPath(chunk.file).stem.lstrip('_')}.py"
    mention = re.compile(rf"\b{re.escape(name)}\b")
    return [
        other
        for other in chunks
        if PurePosixPath(other.file).name == test_file
        and other.file != chunk.file
        and other.symbol != MODULE_SYMBOL
        and mention.search(_body(other.text))
    ]


def _body(text: str) -> str:
    """Chunk text without its header line, if it has one."""
    if text.startswith(HEADER_PREFIX):
        return text.split("\n", 1)[1] if "\n" in text else ""
    return text
