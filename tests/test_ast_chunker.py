from pathlib import Path

from changesrequested.config import Settings
from changesrequested.indexing.chunkers import CHUNKERS
from changesrequested.indexing.chunkers.ast_python import (
    MODULE_SYMBOL,
    chunk_ast,
    header,
    linked_tests,
)
from changesrequested.indexing.chunkers.naive import chunk_naive
from changesrequested.indexing.store import Chunk

FIXTURE = Path(__file__).parent / "fixtures" / "ast_code" / "auth.py"
PATH = "pkg/auth.py"


def fixture_chunks(settings: Settings | None = None) -> list[Chunk]:
    return chunk_ast(PATH, FIXTURE.read_text(), settings or Settings())


def by_symbol(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {c.symbol: c for c in chunks if c.symbol != MODULE_SYMBOL}


def body(chunk: Chunk) -> str:
    return chunk.text.split("\n", 1)[1]


def source_lines(start: int, end: int) -> str:
    lines = FIXTURE.read_text().splitlines(keepends=True)
    return "".join(lines[start - 1 : end])


def test_registry_names_ast() -> None:
    assert CHUNKERS["ast"] is chunk_ast


def test_functions_methods_classes_and_module_chunks_in_file_order() -> None:
    chunks = fixture_chunks()

    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        (MODULE_SYMBOL, 1, 6),
        ("now", 9, 10),
        ("TokenCache", 13, 18),
        ("TokenCache.expired", 20, 22),
        ("TokenCache.refresh", 24, 30),
        ("TokenCache.Error", 32, 35),
        ("fetch", 38, 39),
        (MODULE_SYMBOL, 42, 43),
    ]
    assert {c.file for c in chunks} == {PATH}


def test_every_chunk_starts_with_path_symbol_and_line_range_header() -> None:
    chunks = fixture_chunks()

    for chunk in chunks:
        first = chunk.text.split("\n", 1)[0]
        assert first.startswith(f"# file: {PATH} | symbol: {chunk.symbol} | lines ")
    refresh = by_symbol(chunks)["TokenCache.refresh"]
    assert refresh.text.startswith(
        "# file: pkg/auth.py | symbol: TokenCache.refresh | lines 24-30\n"
    )


def test_function_and_method_chunks_hold_their_source_verbatim() -> None:
    for chunk in fixture_chunks():
        if not chunk.symbol or chunk.symbol in ("TokenCache", "TokenCache.Error"):
            continue
        assert body(chunk) == source_lines(chunk.start_line, chunk.end_line)


def test_ranges_include_decorators() -> None:
    expired = by_symbol(fixture_chunks())["TokenCache.expired"]

    assert body(expired).startswith("    @property\n")


def test_module_chunk_holds_docstring_imports_and_constants() -> None:
    module = fixture_chunks()[0]

    assert '"""Token cache fixture' in module.text
    assert "import time\n" in module.text
    assert "DEFAULT_TTL = 60" in module.text
    assert "def now" not in module.text


def test_class_chunk_is_header_docstring_attributes_and_signatures() -> None:
    cls = by_symbol(fixture_chunks())["TokenCache"]
    text = body(cls)

    assert cls.text.startswith(
        "# file: pkg/auth.py | symbol: TokenCache | lines 13-35\n"
    )
    assert text.startswith("@dataclass\nclass TokenCache:\n")
    assert '"""Caches one token until it expires."""' in text
    assert "    expires_at: float\n" in text
    assert "    @property\n    def expired(self) -> bool:\n        ...\n" in text
    assert "    def refresh(\n" in text and "    ) -> None:\n        ...\n" in text
    assert "    class Error(Exception):\n        ...\n" in text
    assert "self.token = token" not in text
    assert "return self.expires_at" not in text


def test_async_function_is_chunked() -> None:
    assert "async def fetch" in by_symbol(fixture_chunks())["fetch"].text


def numbered_function(n: int, blank_every: int) -> str:
    lines = ["def big():\n"]
    for i in range(1, n):
        lines.append("\n" if i % blank_every == 0 else f"    x{i} = {i}\n")
    lines.append("    return x1\n")
    return "".join(lines)


def test_oversized_function_is_split_on_blank_lines_with_header_repeated() -> None:
    text = numbered_function(25, blank_every=6)  # 26 lines, blanks at 7, 13, ...
    settings = Settings(naive_chunk_lines=10)

    chunks = chunk_ast("big.py", text, settings)

    assert [(c.start_line, c.end_line) for c in chunks] == [
        (1, 6),
        (8, 12),
        (14, 18),
        (20, 26),
    ]
    head = header("big.py", "big", 1, 26)
    lines = text.splitlines(keepends=True)
    for chunk in chunks:
        assert chunk.symbol == "big"
        assert chunk.text == head + "".join(
            lines[chunk.start_line - 1 : chunk.end_line]
        )
        assert chunk.end_line - chunk.start_line + 1 <= 10
        assert lines[chunk.end_line - 1].strip()
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    assert covered >= {n for n, line in enumerate(lines, 1) if line.strip()}


def test_split_packs_blocks_up_to_the_limit() -> None:
    text = numbered_function(25, blank_every=6)

    chunks = chunk_ast("big.py", text, Settings(naive_chunk_lines=13))

    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 12), (14, 26)]


def test_block_without_blank_lines_is_cut_at_the_limit() -> None:
    text = numbered_function(24, blank_every=1000)  # 25 lines, no blanks

    chunks = chunk_ast("big.py", text, Settings(naive_chunk_lines=10))

    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 10), (11, 20), (21, 25)]


def test_function_at_the_limit_is_not_split() -> None:
    text = numbered_function(9, blank_every=3)  # 10 lines

    assert len(chunk_ast("big.py", text, Settings(naive_chunk_lines=10))) == 1


def test_syntax_error_falls_back_to_naive() -> None:
    text = "def broken(:\n    pass\n" * 40
    settings = Settings()

    assert chunk_ast("bad.py", text, settings) == chunk_naive("bad.py", text, settings)


def test_null_byte_falls_back_to_naive() -> None:
    text = "x = 1\x00\n"

    assert chunk_ast("bad.py", text, Settings()) == chunk_naive(
        "bad.py", text, Settings()
    )


def test_blank_file_has_no_chunks() -> None:
    assert chunk_ast("a.py", " \n\n", Settings()) == []


def test_crlf_line_endings_keep_line_numbers() -> None:
    text = "import os\r\n\r\ndef f():\r\n    return os\r\n"

    chunks = chunk_ast("a.py", text, Settings())

    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        (MODULE_SYMBOL, 1, 1),
        ("f", 3, 4),
    ]


TEST_FILE = '''"""Tests for auth."""

from pkg.auth import TokenCache, now


def test_refresh_sets_token():
    cache = TokenCache("a", now())
    cache.refresh("b")
    assert cache.token == "b"


def test_expired_after_ttl():
    assert TokenCache("a", 0).expired


def test_refresher_is_not_refresh():
    assert "refresher"
'''


def test_linked_tests_finds_tests_that_mention_the_symbol() -> None:
    tests = chunk_ast("tests/test_auth.py", TEST_FILE, Settings())
    index = fixture_chunks() + tests
    source = by_symbol(index)

    linked = linked_tests(index, source["TokenCache.refresh"])

    assert [c.symbol for c in linked] == ["test_refresh_sets_token"]
    assert [c.symbol for c in linked_tests(index, source["now"])] == [
        "test_refresh_sets_token"
    ]
    assert [c.symbol for c in linked_tests(index, source["TokenCache"])] == [
        "test_refresh_sets_token",
        "test_expired_after_ttl",
    ]


def test_linked_tests_ignores_other_test_files_and_module_chunks() -> None:
    other = chunk_ast("tests/test_other.py", TEST_FILE, Settings())
    index = fixture_chunks() + other
    source = by_symbol(index)

    assert linked_tests(index, source["TokenCache.refresh"]) == []
    assert linked_tests(index, fixture_chunks()[0]) == []


def test_linked_tests_works_over_naive_chunks() -> None:
    tests = chunk_naive("tests/test_auth.py", TEST_FILE, Settings())
    source = by_symbol(fixture_chunks())["TokenCache.refresh"]

    assert linked_tests(tests, source) == tests


def test_private_module_links_to_test_file_without_underscore() -> None:
    tests = chunk_ast("tests/test_auth.py", TEST_FILE, Settings())
    source = chunk_ast("pkg/_auth.py", FIXTURE.read_text(), Settings())
    refresh = by_symbol(source)["TokenCache.refresh"]

    linked = linked_tests(source + tests, refresh)

    assert [c.symbol for c in linked] == ["test_refresh_sets_token"]
