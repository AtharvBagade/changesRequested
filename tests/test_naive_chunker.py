from pathlib import Path

import pytest

from changesrequested.config import Settings, read_config
from changesrequested.indexing.chunkers import CHUNKERS
from changesrequested.indexing.chunkers.naive import chunk_naive

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def numbered(n: int) -> str:
    return "".join(f"line {i}\n" for i in range(1, n + 1))


def ranges(text: str, settings: Settings) -> list[tuple[int, int]]:
    return [(c.start_line, c.end_line) for c in chunk_naive("a.py", text, settings)]


def test_empty_file_has_no_chunks() -> None:
    assert chunk_naive("a.py", "", Settings()) == []


def test_blank_file_has_no_chunks() -> None:
    assert chunk_naive("a.py", "\n  \n\n", Settings()) == []


def test_one_line_file_without_trailing_newline() -> None:
    [chunk] = chunk_naive("pkg/a.py", "x = 1", Settings())

    assert (chunk.file, chunk.symbol) == ("pkg/a.py", None)
    assert (chunk.start_line, chunk.end_line, chunk.text) == (1, 1, "x = 1")


def test_file_shorter_than_a_window_is_one_chunk() -> None:
    text = numbered(5)

    [chunk] = chunk_naive("a.py", text, Settings())

    assert (chunk.start_line, chunk.end_line, chunk.text) == (1, 5, text)


def test_windows_of_60_lines_overlap_by_10() -> None:
    assert ranges(numbered(150), Settings()) == [(1, 60), (51, 110), (101, 150)]


def test_exact_fit_has_no_trailing_overlap_chunk() -> None:
    assert ranges(numbered(110), Settings()) == [(1, 60), (51, 110)]


def test_chunk_text_matches_its_line_range() -> None:
    text = numbered(130)
    lines = text.splitlines(keepends=True)

    for chunk in chunk_naive("a.py", text, Settings()):
        assert chunk.text == "".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_window_comes_from_settings() -> None:
    settings = Settings(naive_chunk_lines=4, naive_chunk_overlap=1)

    assert ranges(numbered(10), settings) == [(1, 4), (4, 7), (7, 10)]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_bad_window_settings_are_rejected(size: int, overlap: int) -> None:
    settings = Settings(naive_chunk_lines=size, naive_chunk_overlap=overlap)

    with pytest.raises(ValueError, match="naive_chunk_overlap"):
        chunk_naive("a.py", "x = 1\n", settings)


def test_committed_config_sets_60_lines_with_10_overlap() -> None:
    settings = read_config(REPO_CONFIG).settings

    assert (settings.naive_chunk_lines, settings.naive_chunk_overlap) == (60, 10)


def test_registry_names_naive() -> None:
    assert CHUNKERS["naive"] is chunk_naive
