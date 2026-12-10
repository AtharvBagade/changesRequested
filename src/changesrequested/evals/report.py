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

from changesrequested.evals.adjudication import (
    DEFAULT_LABELS,
    Label,
    check_labels,
    load_labels,
    read_results,
    unmatched_findings,
)
from changesrequested.evals.cases import EvalDataError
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


# Study B.

# Values every Study B line must agree on, and values each model's lines must.
STUDY_B_PINS = ("config", "corpus", "corpus_commit", "versions")
MODEL_PINS = ("model", "provider", "quant", "date", "commit")


def load_study_b(results_dir: Path) -> dict[str, list[dict]]:
    """Model name -> its lines, from every <results_dir>/study_b/*.jsonl.

    Models are sorted by name. A model's lines may come from any file (`--out`
    writes several models to one), but each case and run must appear once.
    """
    directory = results_dir / "study_b"
    if not directory.is_dir():
        return {}
    try:
        lines = read_results(directory)
    except (EvalDataError, ValueError) as exc:
        raise ReportError(str(exc)) from None
    loaded: dict[str, list[dict]] = {}
    seen = set()
    for line in lines:
        key = (line.get("model_name"), line.get("case"), line.get("run"))
        if None in key:
            raise ReportError(
                f"{directory} holds a line without model_name, case or run"
            )
        if key in seen:
            raise ReportError(f"{directory} holds {key[0]} {key[1]} run {key[2]} twice")
        seen.add(key)
        loaded.setdefault(str(key[0]), []).append(line)
    return dict(sorted(loaded.items()))


def render_study_b(results: dict[str, list[dict]], labels: dict[str, Label]) -> str:
    """The Study B block: pinned values, one row per model, then notes."""
    # Imported here so `chreq report` loads the review graph only when needed.
    from changesrequested.evals.study_b import study_b_metrics

    if not results:
        return "_No Study B results yet._\n"
    every_line = [line for lines in results.values() for line in lines]
    pins = {key: _one(every_line, key, "Study B") for key in STUDY_B_PINS}
    models = {
        name: {key: _one(lines, key, name) for key in MODEL_PINS}
        for name, lines in results.items()
    }
    try:
        stale = check_labels(labels, unmatched_findings(every_line))
    except EvalDataError as exc:
        raise ReportError(str(exc)) from None
    metrics = {name: study_b_metrics(lines, labels) for name, lines in results.items()}
    parts = [
        _render_b_pins(pins, models, metrics),
        _render_b_table(models, metrics),
        _render_b_notes(stale),
    ]
    return "\n".join(parts)


def _render_b_pins(pins: dict, models: dict[str, dict], metrics: dict) -> str:
    commit = pins["corpus_commit"] or "unpinned"
    versions = pins["versions"]
    packages = ", ".join(
        f"{name} {versions[name] or 'not installed'}" for name in sorted(versions)
    )
    rows = [
        f"- Corpus: {pins['corpus']} at `{commit}`",
        f"- Retrieval config: `{pins['config']}`",
        f"- Packages: {packages}",
    ]
    for name, model in models.items():
        sha = model["commit"]
        rows.append(
            f"- {name}: `{model['model']}` ({model['provider']}), "
            f"quant {model['quant'] or NO_VALUE}, {metrics[name]['runs']} runs "
            f"on {model['date']} at `{str(sha)[:7] if sha else 'unknown'}`"
        )
    return "**Pinned versions**\n\n" + "\n".join(rows) + "\n"


B_HEADER = (
    "| Model | Quant | Bug catch | Spread across runs | Context-dependent catch "
    "| Spread across runs | False alarms | Unlabeled | Real extra bugs "
    "| Citation validity | Schema failures | Repaired | Completion "
    "| Latency p50 / p95 | Tokens in / out per review | Cost per review |"
)


def _render_b_table(models: dict[str, dict], metrics: dict[str, dict]) -> str:
    rows = [B_HEADER, "| " + " | ".join(["---"] * (B_HEADER.count("|") - 1)) + " |"]
    for name, model in models.items():
        m = metrics[name]
        alarms = m["false_alarm"]
        false_alarm = _fraction(alarms["invalid"])
        if alarms["provisional"]:
            false_alarm += " provisional"
        cells = [
            f"`{model['model']}`",
            model["quant"] or NO_VALUE,
            _fraction(m["catch"]),
            _spread(m["catch"]),
            _fraction(m["context_catch"]),
            _spread(m["context_catch"]),
            false_alarm,
            f"{alarms['unlabeled']} of {alarms['unmatched']} unmatched",
            _fraction(alarms["valid"]),
            _fraction(m["citation_validity"]),
            _fraction(m["schema_fail"]),
            _fraction(m["repaired"]),
            _fraction(m["completed"]),
            f"{m['latency_p50_s']:.1f} s / {m['latency_p95_s']:.1f} s",
            f"{m['tokens_in_mean']:.0f} / {m['tokens_out_mean']:.0f}",
            _cost(m["cost_usd_mean"]),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def _render_b_notes(stale: list[str]) -> str:
    notes = [
        (
            "Catches are pooled over runs; the spread lists each run's catches. "
            "False alarms are unmatched findings labeled invalid in the "
            "adjudication pass, over all verified findings. A rate marked "
            "provisional still has unlabeled unmatched findings, which are not "
            "counted as false alarms. Real extra bugs are unmatched findings "
            "labeled valid."
        ),
    ]
    if stale:
        ids = ", ".join(f"`{finding}`" for finding in stale)
        notes.append(
            f"Adjudication labels that match no finding in these results "
            f"({len(stale)}): {ids}."
        )
    return "\n\n".join(notes) + "\n"


def _fraction(count: dict[str, Any]) -> str:
    rate = count["rate"]
    pct = "n/a" if rate is None else f"{rate:.0%}"
    return f"{count['n']}/{count['total']} ({pct})"


def _spread(count: dict[str, Any]) -> str:
    """Each run's count, e.g. `2, 3, 2 of 3` when every run had 3 cases."""
    per_run = count["per_run"]
    if not per_run:
        return NO_VALUE
    runs = len(per_run)
    counts = ", ".join(str(n) for n in per_run)
    if count["total"] % runs:
        return counts
    return f"{counts} of {count['total'] // runs}"


def _cost(dollars: float | None) -> str:
    return "unknown (no price)" if dollars is None else f"${dollars:.4f}"


# The README.

# Marker name -> renders its block from the results directory and the
# adjudication labels file.
SECTIONS: dict[str, Callable[[Path, Path], str]] = {
    "study-a": lambda results_dir, _labels: render_study_a(load_study_a(results_dir)),
    "study-b": lambda results_dir, labels: render_study_b(
        load_study_b(results_dir), _read_labels(labels)
    ),
}


def _read_labels(path: Path) -> dict[str, Label]:
    try:
        return load_labels(path)
    except EvalDataError as exc:
        raise ReportError(str(exc)) from None


def render_readme(
    text: str, results_dir: Path, labels: Path = DEFAULT_LABELS
) -> str:
    """The README text with every section's block re-rendered from results.

    `labels` is the adjudication file; a missing file means nothing is labeled.
    """
    for name, render in SECTIONS.items():
        text = replace_block(text, name, render(results_dir, labels))
    return text
