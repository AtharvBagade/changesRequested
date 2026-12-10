from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.config import Settings
from changesrequested.indexing import build
from changesrequested.indexing.build import index_dir, python_files
from changesrequested.indexing.store import read_store

runner = CliRunner()

CONFIG = """
settings:
  naive_chunk_lines: 3
  naive_chunk_overlap: 1
  embedding_model: some/model
models:
  - name: local
    provider: ollama
    model: m
    endpoint: http://localhost:1/v1
"""


def fake_embed(texts: list[str], settings: Settings) -> np.ndarray:
    return np.ones((len(texts), 4), dtype=np.float32)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    files = {
        "pkg/a.py": "a = 1\nb = 2\nc = 3\nd = 4\n",
        "pkg/empty.py": "",
        "tests/test_a.py": "def test_a():\n    pass\n",
        "README.md": "not python\n",
        ".venv/lib/x.py": "skip = True\n",
        "venv/y.py": "skip = True\n",
        "pkg/__pycache__/z.py": "skip = True\n",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yaml").write_text(CONFIG)
    monkeypatch.chdir(work)
    monkeypatch.setattr(build, "embed", fake_embed)
    return work


def test_python_files_skips_hidden_dirs_and_virtualenvs(repo: Path) -> None:
    assert python_files(repo) == [
        Path("pkg/a.py"),
        Path("pkg/empty.py"),
        Path("tests/test_a.py"),
    ]


def test_index_command_writes_a_readable_store(repo: Path, workdir: Path) -> None:
    result = runner.invoke(app, ["index", str(repo), "--chunker", "naive"])

    assert result.exit_code == 0, result.output
    assert "3 chunks from 2 files" in result.output
    chunks, vectors = read_store(workdir / index_dir("demo", "naive"))
    assert [(c.file, c.start_line, c.end_line) for c in chunks] == [
        ("pkg/a.py", 1, 3),
        ("pkg/a.py", 3, 4),
        ("tests/test_a.py", 1, 2),
    ]
    assert vectors.shape == (3, 4)


def test_index_rejects_unknown_chunker(repo: Path, workdir: Path) -> None:
    result = runner.invoke(app, ["index", str(repo), "--chunker", "nope"])

    assert result.exit_code == 1
    assert "unknown chunker" in result.output


def test_index_without_python_files_fails(tmp_path: Path, workdir: Path) -> None:
    empty = tmp_path / "nothing"
    empty.mkdir()

    result = runner.invoke(app, ["index", str(empty)])

    assert result.exit_code == 1
    assert "no Python code" in result.output
