"""Baseline chunker: fixed windows of lines with overlap, blind to syntax."""

from changesrequested.config import Settings
from changesrequested.indexing.store import Chunk


def chunk_naive(path: str, text: str, settings: Settings) -> list[Chunk]:
    """Split one file into windows of naive_chunk_lines lines.

    Consecutive windows share naive_chunk_overlap lines. Line ranges are
    1-based and inclusive. Naive chunks carry no symbol.
    """
    size, overlap = settings.naive_chunk_lines, settings.naive_chunk_overlap
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(
            "need naive_chunk_lines >= 1 and 0 <= naive_chunk_overlap < "
            f"naive_chunk_lines, got {size} and {overlap}"
        )
    if not text.strip():
        return []
    lines = text.splitlines(keepends=True)
    chunks = []
    for start in range(0, len(lines), size - overlap):
        window = lines[start : start + size]
        end = start + len(window)
        chunks.append(Chunk(path, None, start + 1, end, "".join(window)))
        if end == len(lines):
            break
    return chunks
