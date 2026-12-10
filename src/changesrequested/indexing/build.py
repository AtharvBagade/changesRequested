"""Build an index of a target repo: find Python files, chunk, embed, store.

An index lives at indexes/<repo name>/<chunker>/, relative to the working
directory. Readers find it with index_dir and load it with read_store.
"""

from pathlib import Path

from changesrequested.config import Settings
from changesrequested.indexing.chunkers import CHUNKERS
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import Chunk, write_store

INDEX_ROOT = Path("indexes")

# Directories that hold no first-party code. Hidden directories are skipped too.
SKIP_DIRS = {"__pycache__", "venv", "env", "site-packages", "node_modules"}


def index_dir(repo_name: str, chunker: str, root: Path = INDEX_ROOT) -> Path:
    return root / repo_name / chunker


def python_files(repo: Path) -> list[Path]:
    """Repo-relative paths of the *.py files to index, sorted."""
    found = []
    for path in repo.rglob("*.py"):
        relative = path.relative_to(repo)
        if path.is_file() and not _skipped(relative.parts[:-1]):
            found.append(relative)
    return sorted(found)


def _skipped(dirs: tuple[str, ...]) -> bool:
    return any(part.startswith(".") or part in SKIP_DIRS for part in dirs)


def chunk_repo(repo: Path, chunker: str, settings: Settings) -> list[Chunk]:
    chunk_file = CHUNKERS[chunker]
    chunks = []
    for relative in python_files(repo):
        text = (repo / relative).read_text(encoding="utf-8", errors="replace")
        chunks.extend(chunk_file(relative.as_posix(), text, settings))
    return chunks


def build_index(
    repo: Path, chunker: str, settings: Settings, root: Path = INDEX_ROOT
) -> tuple[Path, list[Chunk]]:
    """Chunk and embed repo, replacing any index it already has."""
    chunks = chunk_repo(repo, chunker, settings)
    if not chunks:
        raise ValueError(f"no Python code to index under {repo}")
    vectors = embed([chunk.text for chunk in chunks], settings)
    directory = index_dir(repo.resolve().name, chunker, root)
    write_store(directory, chunks, vectors)
    return directory, chunks
