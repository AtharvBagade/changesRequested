"""Study A: score one retrieval config against the labeled retrieval cases.

The configs, metrics and results line are defined in docs/spec/retrieval.md
(Configs, Metrics) and docs/spec/evals.md (Results format).
"""

import datetime
import importlib.metadata
import json
import platform
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from changesrequested.config import Settings
from changesrequested.evals.cases import DiffCase, LineRange, QuestionCase
from changesrequested.evals.edits import build_diff
from changesrequested.indexing.build import build_index
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import Chunk, read_store
from changesrequested.retrieval.factory import make_retriever
from changesrequested.retrieval.vector import EmbedFn

# Every case retrieves this many chunks. hit@5 reads the first 5 of them, and
# MRR is cut off at this depth (a first hit below rank 8 scores 0).
K = 8
HIT_KS = (5, 8)
# One token estimate for the whole project: characters / 4, rounded down.
CHARS_PER_TOKEN = 4
PINS_SCRIPT = Path("scripts/fetch_corpora.sh")
WARM_UP_QUERY = "warm up"
# Distributions whose versions can change a Study A number. Recorded in every
# line so `chreq report` prints what ran, not what is installed at report time.
PINNED_PACKAGES = (
    "numpy",
    "rank-bm25",
    "sentence-transformers",
    "torch",
    "transformers",
)

Case = DiffCase | QuestionCase


@dataclass(frozen=True)
class StudyAConfig:
    chunker: str
    retriever: str


# docs/spec/retrieval.md, Configs. `hybrid_rerank` is built by make_retriever
# once the reranker lands; until then A5 fails with the factory's error.
CONFIGS: dict[str, StudyAConfig] = {
    "A1": StudyAConfig("naive", "vector"),
    "A2": StudyAConfig("ast", "vector"),
    "A3": StudyAConfig("ast", "bm25"),
    "A4": StudyAConfig("ast", "hybrid"),
    "A5": StudyAConfig("ast", "hybrid_rerank"),
    "A6": StudyAConfig("naive", "hybrid"),
}


def overlaps(chunk: Chunk, relevant: LineRange) -> bool:
    """Same file and the inclusive line ranges share at least one line."""
    start, end = relevant.lines
    return (
        chunk.file == relevant.file
        and chunk.start_line <= end
        and start <= chunk.end_line
    )


def is_hit(chunk: Chunk, relevant: Sequence[LineRange]) -> bool:
    return any(overlaps(chunk, entry) for entry in relevant)


def estimate_tokens(texts: Sequence[str]) -> int:
    return sum(len(text) for text in texts) // CHARS_PER_TOKEN


def score_case(retrieved: Sequence[Chunk], relevant: Sequence[LineRange]) -> dict:
    """The per-case metrics for a ranked list of chunks, best first."""
    top = list(retrieved[:K])
    hit_ranks = [rank for rank, c in enumerate(top, start=1) if is_hit(c, relevant)]
    first = hit_ranks[0] if hit_ranks else None
    found = sum(1 for entry in relevant if any(overlaps(c, entry) for c in top))
    metrics: dict[str, Any] = {
        f"hit_at_{k}": first is not None and first <= k for k in HIT_KS
    }
    metrics.update(
        first_hit_rank=first,
        rr=1 / first if first else 0.0,
        relevant_found=found,
        relevant_total=len(relevant),
        recall_at_8=found / len(relevant),
        tokens=estimate_tokens([c.text for c in top]),
    )
    return metrics


def case_query(case: Case, repo: Path) -> str:
    """A question's text, or the unified diff rebuilt from a diff case's edits."""
    if isinstance(case, QuestionCase):
        return case.query
    return build_diff(repo, case.edits)


def read_pins(script: Path = PINS_SCRIPT) -> dict[str, str]:
    """Corpus name -> pinned commit, from the CORPORA list in fetch_corpora.sh."""
    if not script.is_file():
        return {}
    pins = {}
    for line in script.read_text().splitlines():
        parts = line.strip().strip('"').split()
        if len(parts) == 3 and parts[1].startswith("https://"):
            pins[parts[0]] = parts[2]
    return pins


def package_versions() -> dict[str, str | None]:
    """Python and PINNED_PACKAGES versions, None for a package not installed."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in PINNED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def corpus_commit(repo: Path, pins: dict[str, str]) -> str | None:
    """The repo's pinned commit, or None for an unpinned repo such as a fixture.

    A pinned corpus that is its own git checkout must be at its pin.
    """
    pin = pins.get(repo.resolve().name)
    if pin and (repo / ".git").exists():
        head = _git_head(repo)
        if head != pin:
            raise ValueError(
                f"{repo} is at {head}, but its pinned commit is {pin} "
                "(run ./scripts/fetch_corpora.sh)"
            )
    return pin


def _git_head(directory: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def run_config(
    name: str,
    cases: Sequence[Case],
    repo: Path,
    settings: Settings,
    embed_fn: EmbedFn | None = None,
    pins: dict[str, str] | None = None,
) -> list[dict]:
    """One results line per case for config `name` (A1 to A6).

    The index is built fresh into a temporary directory and timed. The
    embedding model is loaded before the build clock starts, and one untimed
    warm-up retrieve runs before the cases, so no timing includes a model load.
    """
    if name not in CONFIGS:
        raise ValueError(f"unknown config '{name}' (known: {', '.join(CONFIGS)})")
    config = CONFIGS[name]
    embed_fn = embed_fn or embed
    commit = corpus_commit(repo, read_pins() if pins is None else pins)
    queries = {case.id: case_query(case, repo) for case in cases}

    embed_fn([WARM_UP_QUERY], settings)
    with tempfile.TemporaryDirectory(prefix="chreq-study-a-") as root:
        started = time.perf_counter()
        directory, _ = build_index(repo, config.chunker, settings, Path(root))
        build_seconds = time.perf_counter() - started
        chunks, vectors = read_store(directory)

    retriever = make_retriever(config.retriever, chunks, vectors, settings, embed_fn)
    # One untimed retrieve loads anything the retriever loads lazily, such as
    # the reranker's cross-encoder, so no case's latency includes a model load.
    retriever.retrieve(WARM_UP_QUERY, K)
    shared = {
        "study": "A",
        "config": name,
        "chunker": config.chunker,
        "retriever": config.retriever,
        "k": K,
        "embedding_model": settings.embedding_model,
        "rerank_model": (
            settings.rerank_model if config.retriever == "hybrid_rerank" else None
        ),
        "versions": package_versions(),
        "corpus": repo.resolve().name,
        "corpus_commit": commit,
        "index_chunks": len(chunks),
        "index_build_s": round(build_seconds, 3),
        "date": datetime.date.today().isoformat(),
        "commit": _git_head(Path.cwd()),
    }
    lines = []
    for case in cases:
        started = time.perf_counter()
        hits = retriever.retrieve(queries[case.id], K)
        latency = time.perf_counter() - started
        retrieved = [hit.chunk for hit in hits]
        lines.append(
            {
                **shared,
                "case": case.id,
                "kind": case.kind,
                "split": case.split,
                **score_case(retrieved, case.relevant),
                "latency_s": round(latency, 4),
                "retrieved": [_location(c) for c in retrieved],
            }
        )
    return lines


def _location(chunk: Chunk) -> dict:
    lines = [chunk.start_line, chunk.end_line]
    return {"file": chunk.file, "symbol": chunk.symbol, "lines": lines}


def default_out(name: str, settings: Settings) -> Path:
    return settings.results_dir / "study_a" / f"{name}.jsonl"


def write_results(lines: Sequence[dict], out: Path) -> None:
    """Replace out with one JSON line per entry."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(line) + "\n" for line in lines))


def summarize(lines: Sequence[dict]) -> str:
    """A small per-split table: counts next to percentages."""
    header = (
        f"{'split':<8} {'cases':>5} {'hit@5':>11} {'hit@8':>11} {'MRR':>5} "
        f"{'recall@8':>12} {'tokens':>6} {'latency':>8}"
    )
    rows = [header]
    for split in ("heldout", "tuning"):
        group = [line for line in lines if line["split"] == split]
        if group:
            rows.append(_summary_row(split, group))
    if lines:
        build = lines[0]["index_build_s"]
        rows.append(f"index: {lines[0]['index_chunks']} chunks built in {build:.2f}s")
    return "\n".join(rows)


def _summary_row(split: str, group: list[dict]) -> str:
    n = len(group)

    def count(key: str) -> str:
        hits = sum(1 for line in group if line[key])
        return f"{hits}/{n} {hits / n:.0%}"

    found = sum(line["relevant_found"] for line in group)
    total = sum(line["relevant_total"] for line in group)
    mrr = sum(line["rr"] for line in group) / n
    tokens = sum(line["tokens"] for line in group) / n
    latency = sum(line["latency_s"] for line in group) / n
    return (
        f"{split:<8} {n:>5} {count('hit_at_5'):>11} {count('hit_at_8'):>11} "
        f"{mrr:>5.2f} {f'{found}/{total} {found / total:.0%}':>12} "
        f"{tokens:>6.0f} {latency:>7.3f}s"
    )
