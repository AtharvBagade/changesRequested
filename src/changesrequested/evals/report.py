"""`chreq report`: render README tables from results/ between marker comments.

Each table lives between `<!-- chreq:<name>:start -->` and
`<!-- chreq:<name>:end -->`. Only the text between a pair of markers is
replaced, so the rest of the README is left byte for byte. The output depends
only on the results files, so rerunning on the same results changes nothing.
See docs/spec/evals.md (Rules, Report).
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from changesrequested.evals.study_a import CONFIGS

SPLITS = (("heldout", "Held-out cases"), ("tuning", "Tuning cases"))
# Values every Study A line must agree on, so one pinned value can be printed.
SHARED_PINS = ("corpus", "corpus_commit", "embedding_model", "k", "versions")
MISSING = "missing"
NO_VALUE = "–"


class ReportError(Exception):
    """Results or README that cannot be rendered; nothing is written."""


def start_marker(name: str) -> str:
    return f"<!-- chreq:{name}:start -->"


def end_marker(name: str) -> str:
    return f"<!-- chreq:{name}:end -->"


def replace_block(text: str, name: str, block: str) -> str:
    """Put block between the `name` markers. The markers must appear once each."""
    start, end = start_marker(name), end_marker(name)
    for marker in (start, end):
        count = text.count(marker)
        if count != 1:
            raise ReportError(
                f"README must contain {marker} exactly once (found {count})"
            )
    head, rest = text.split(start)
    if end in head:
        raise ReportError(f"{end} comes before {start}")
    tail = rest.split(end)[1]
    return f"{head}{start}\n{block}\n{end}{tail}"


# Study A.


def load_study_a(results_dir: Path) -> dict[str, list[dict]]:
    """Config name -> its lines, from <results_dir>/study_a/<config>.jsonl.

    Configs without a file are left out; the table shows them as missing.
    """
    loaded = {}
    for name in CONFIGS:
        path = results_dir / "study_a" / f"{name}.jsonl"
        if not path.is_file():
            continue
        lines = [
            json.loads(raw)
            for raw in path.read_text(encoding="utf-8").splitlines()
            if raw.strip()
        ]
        if not lines:
            raise ReportError(f"{path} has no results lines")
        for line in lines:
            if line.get("study") != "A" or line.get("config") != name:
                raise ReportError(f"{path} holds a line that is not Study A {name}")
            if line.get("split") not in dict(SPLITS):
                raise ReportError(f"{path}: case {line.get('case')} has no known split")
        loaded[name] = lines
    return loaded


def _one(lines: Sequence[dict], key: str, where: str) -> Any:
    """The single value of key across lines, or a ReportError if they disagree."""
    if any(key not in line for line in lines):
        raise ReportError(
            f"{where} results lack '{key}'; rerun them with the current chreq"
        )
    values = {json.dumps(line[key], sort_keys=True) for line in lines}
    if len(values) > 1:
        raise ReportError(
            f"{where} results disagree on '{key}': {', '.join(sorted(values))}; "
            "rerun them so every line was produced with the same pinned value"
        )
    return lines[0][key]


def render_study_a(results: dict[str, list[dict]]) -> str:
    """The Study A block: pinned versions, then held-out and tuning tables."""
    if not results:
        return "_No Study A results yet._\n"
    every_line = [line for lines in results.values() for line in lines]
    pins = {key: _one(every_line, key, "Study A") for key in SHARED_PINS}
    parts = [_render_pins(results, pins)]
    for split, title in SPLITS:
        parts.append(f"#### {title}\n\n{_render_table(results, split)}")
    return "\n".join(parts)


def _render_pins(results: dict[str, list[dict]], pins: dict) -> str:
    commit = pins["corpus_commit"] or "unpinned"
    rows = [
        f"- Corpus: {pins['corpus']} at `{commit}`",
        f"- Embedding model: `{pins['embedding_model']}`",
    ]
    if "A5" in results:
        reranker = _one(results["A5"], "rerank_model", "A5")
        rows.append(f"- Reranker (A5): `{reranker}`")
    rows.append(f"- Retrieved per case: k = {pins['k']}")
    versions = pins["versions"]
    packages = ", ".join(
        f"{name} {versions[name] or 'not installed'}" for name in sorted(versions)
    )
    rows.append(f"- Packages: {packages}")
    runs = []
    for name, lines in results.items():
        date = _one(lines, "date", name)
        sha = _one(lines, "commit", name)
        runs.append(f"{name} {date} at `{str(sha)[:7] if sha else 'unknown'}`")
    rows.append(f"- Runs: {', '.join(runs)}")
    return "**Pinned versions**\n\n" + "\n".join(rows) + "\n"


HEADER = (
    "| Config | Chunker | Retriever | Cases | hit@5 | hit@8 | MRR | recall@8 "
    "| Avg tokens | Mean latency | Index build |"
)


def _render_table(results: dict[str, list[dict]], split: str) -> str:
    rows = [HEADER, "| " + " | ".join(["---"] * (HEADER.count("|") - 1)) + " |"]
    for name, config in CONFIGS.items():
        lines = results.get(name)
        group = [line for line in lines or [] if line["split"] == split]
        if lines is None:
            cells = [MISSING] + [NO_VALUE] * 7
        elif not group:
            cells = ["0"] + [NO_VALUE] * 7
        else:
            cells = _metric_cells(group, _one(lines, "index_build_s", name))
        cells = [name, config.chunker, config.retriever, *cells]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def _metric_cells(group: Sequence[dict], build_s: float) -> list[str]:
    n = len(group)
    found = sum(line["relevant_found"] for line in group)
    total = sum(line["relevant_total"] for line in group)
    return [
        str(n),
        _count(sum(1 for line in group if line["hit_at_5"]), n),
        _count(sum(1 for line in group if line["hit_at_8"]), n),
        f"{sum(line['rr'] for line in group) / n:.2f}",
        _count(found, total),
        f"{sum(line['tokens'] for line in group) / n:.0f}",
        f"{sum(line['latency_s'] for line in group) / n:.3f} s",
        f"{build_s:.2f} s",
    ]


def _count(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})"


# The README.

# Marker name -> renders its block from the results directory. Study B (CR-40)
# adds its own entry and markers here.
SECTIONS: dict[str, Callable[[Path], str]] = {
    "study-a": lambda results_dir: render_study_a(load_study_a(results_dir)),
}


def render_readme(text: str, results_dir: Path) -> str:
    """The README text with every section's block re-rendered from results."""
    for name, render in SECTIONS.items():
        text = replace_block(text, name, render(results_dir))
    return text
