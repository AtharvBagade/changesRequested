"""Chunkers turn one file into chunks.

Every chunker has the Chunker signature: a repo-relative POSIX path, the
file's text and the settings, returning chunks in file order with 1-based
inclusive line ranges.
"""

from collections.abc import Callable

from changesrequested.config import Settings
from changesrequested.indexing.chunkers.ast_python import chunk_ast
from changesrequested.indexing.chunkers.naive import chunk_naive
from changesrequested.indexing.store import Chunk

Chunker = Callable[[str, str, Settings], list[Chunk]]

CHUNKERS: dict[str, Chunker] = {"naive": chunk_naive, "ast": chunk_ast}
