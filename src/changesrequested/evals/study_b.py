"""Study B: run the review graph on the seeded bugs and score it.

The catch rule, metrics and results line are defined in docs/spec/evals.md
(Study B, Metrics, Study B lines). Every case is reviewed `runs` times per
model. Each run salts the response cache with its run index, so runs are
separate model calls while rerunning the same run index is free.
"""

import dataclasses
import datetime
import hashlib
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from changesrequested.agent.graph import load_context, run_review
from changesrequested.agent.schemas import Finding
from changesrequested.agent.state import ReviewState
from changesrequested.config import AnyModel, CloudModel, LocalModel, Settings
from changesrequested.evals.adjudication import Label, false_alarms
from changesrequested.evals.cases import Edit, LineRange, SeededBug
from changesrequested.evals.edits import build_diff
from changesrequested.evals.study_a import (
    _git_head,
    corpus_commit,
    package_versions,
    read_pins,
)
from changesrequested.indexing.build import INDEX_ROOT
from changesrequested.models.cache import DEFAULT_CACHE_DIR
from changesrequested.models.factory import make_adapter
from changesrequested.retrieval.factory import retriever_name

# A finding within this many lines of a bug's range, in the same file, catches it.
CATCH_TOLERANCE = 3
DEFAULT_RUNS = 3
# Unchanged lines around each hunk of the diff the model reviews.
DIFF_CONTEXT = 3
MODEL_NODES = ("grade_context", "rewrite_query", "analyze", "analyze_repair")

QuantFn = Callable[[AnyModel], str | None]


# The catch rule


def changed_range(location: LineRange, edits: Sequence[Edit]) -> tuple[int, int]:
    """The bug's range moved to line numbers of the changed file.

    `location` refers to the checkout before the edits, while a finding's line
    refers to the changed file, so lines added or removed above the range
    shift it, and those inside it stretch or shrink it.
    """
    start, end = location.lines
    same_file = [e for e in edits if e.file == location.file]

    def delta(edits_before: list[Edit]) -> int:
        return sum(len(e.new) - len(e.old) for e in edits_before)

    # An edit is above a line when its old lines end before it (an insert
    # at or above the line counts).
    above_start = [e for e in same_file if e.line + len(e.old) <= start]
    through_end = [
        e for e in same_file if e.line <= end and e.line + len(e.old) <= end + 1
    ]
    new_start = start + delta(above_start)
    new_end = end + delta(through_end)
    return new_start, max(new_start, new_end)


def is_catch(finding: Finding, bug: SeededBug) -> bool:
    """Same file, and the line within CATCH_TOLERANCE of the bug's range."""
    if bug.location is None or finding.file != bug.location.file:
        return False
    start, end = changed_range(bug.location, bug.edits)
    return start - CATCH_TOLERANCE <= finding.line <= end + CATCH_TOLERANCE


def finding_id(model_name: str, case: str, finding: Finding) -> str:
    """Stable across runs and reruns, so one adjudication label covers repeats."""
    blob = json.dumps(
        [model_name, case, finding.file, finding.line, finding.claim],
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _finding_record(model_name: str, case: str, finding: Finding) -> dict:
    return {
        "id": finding_id(model_name, case, finding),
        "file": finding.file,
        "line": finding.line,
        "severity": finding.severity,
        "claim": finding.claim,
    }


# One results line


def cost_usd(entry: AnyModel, tokens_in: int, tokens_out: int) -> float | None:
    """Dollars for a review: 0 for local and mock, None if a price is unset."""
    if not isinstance(entry, CloudModel):
        return 0.0
    if entry.price_in_per_mtok is None or entry.price_out_per_mtok is None:
        return None
    dollars = (
        tokens_in * entry.price_in_per_mtok + tokens_out * entry.price_out_per_mtok
    ) / 1_000_000
    return round(dollars, 6)


def score_review(
    state: ReviewState, bug: SeededBug, entry: AnyModel
) -> dict[str, Any]:
    """The per-review fields of a results line. Catches use verified findings."""
    matched, unmatched = [], []
    for finding in state.findings:
        record = _finding_record(entry.name, bug.id, finding)
        (matched if is_catch(finding, bug) else unmatched).append(record)
    model_usage = [u for u in state.usage if u.node in MODEL_NODES]
    tokens_in = sum(u.tokens_in for u in state.usage)
    tokens_out = sum(u.tokens_out for u in state.usage)
    return {
        "needs_context": bug.needs_context,
        "is_clean": bug.is_clean,
        "caught": None if bug.is_clean else bool(matched),
        "findings": len(state.findings),
        "dropped": len(state.dropped_findings),
        "matched_findings": matched,
        "unmatched_findings": unmatched,
        "citations": state.citations.model_dump(),
        "schema_fail": state.schema_fail,
        "repaired": state.repaired,
        "fallback": state.fallback,
        "completed": bool(state.report) and not state.fallback,
        "cached": bool(model_usage) and all(u.cached for u in model_usage),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_s": round(sum(u.latency_s for u in state.usage), 4),
        "cost_usd": cost_usd(entry, tokens_in, tokens_out),
    }


# Quantization


def ollama_quant(entry: AnyModel, timeout: float = 5.0) -> str | None:
    """`details.quantization_level` from Ollama's /api/show, or None.

    None for cloud and mock entries, for vLLM (no such endpoint), and when the
    server cannot be reached or does not say.
    """
    if not isinstance(entry, LocalModel) or entry.provider != "ollama":
        return None
    base = entry.endpoint.rstrip("/").removesuffix("/v1")
    request = urllib.request.Request(
        f"{base}/api/show",
        data=json.dumps({"model": entry.model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None
    details = data.get("details") if isinstance(data, dict) else None
    level = details.get("quantization_level") if isinstance(details, dict) else None
    return level if isinstance(level, str) and level else None


# The runner


def run_model(
    entry: AnyModel,
    bugs: Sequence[SeededBug],
    repo: Path,
    chunker: str,
    settings: Settings,
    runs: int = DEFAULT_RUNS,
    *,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    index_root: Path = INDEX_ROOT,
    pins: dict[str, str] | None = None,
    quant_fn: QuantFn = ollama_quant,
    retrieval: bool = True,
) -> list[dict]:
    """One results line per case and run (1-based) for one model entry.

    Raises IndexNotFoundError if the repo has no index for the chunker (needed
    only with retrieval on). The model sees only the diff rebuilt from each
    case's edits, never its `description` or location. With `retrieval`
    False the graph runs on an empty context, and every line says so.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    commit = corpus_commit(repo, read_pins() if pins is None else pins)
    diffs = {bug.id: build_diff(repo, bug.edits, context=DIFF_CONTEXT) for bug in bugs}
    base_adapter = make_adapter(entry, cache_dir=cache_dir)
    ctx, index_id = load_context(
        repo,
        chunker,
        settings,
        base_adapter,
        index_root=index_root,
        retrieval=retrieval,
    )
    retriever = retriever_name(settings) if retrieval else "none"
    shared = {
        "study": "B",
        "config": f"{chunker}-{retriever}",
        "retrieval": retrieval,
        "model": entry.model,
        "model_name": entry.name,
        "provider": entry.provider,
        "quant": quant_fn(entry),
        "date": datetime.date.today().isoformat(),
        "commit": _git_head(Path.cwd()),
        "corpus": repo.resolve().name,
        "corpus_commit": commit,
        "versions": package_versions(),
    }
    lines = []
    for run in range(1, runs + 1):
        adapter = make_adapter(entry, cache_dir=cache_dir, cache_salt=f"run-{run}")
        run_ctx = dataclasses.replace(ctx, adapter=adapter)
        for bug in bugs:
            state = run_review(run_ctx, diffs[bug.id], index_id)
            lines.append(
                {
                    **shared,
                    "case": bug.id,
                    "run": run,
                    **score_review(state, bug, entry),
                }
            )
    return lines


def default_out(model_name: str, settings: Settings, retrieval: bool = True) -> Path:
    """One file per model. No-retrieval runs go to their own directory, so
    they never replace normal Study B results."""
    directory = "study_b" if retrieval else "study_b_no_retrieval"
    return settings.results_dir / directory / f"{model_name}.jsonl"


def write_results(lines: Sequence[dict], out: Path) -> None:
    """Replace out with one JSON line per entry."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(line) + "\n" for line in lines))


# Metrics


def _count(hits: int, total: int) -> dict[str, Any]:
    return {"n": hits, "total": total, "rate": hits / total if total else None}


def _catch(lines: list[dict]) -> dict[str, Any]:
    """Pooled catches over every run, and the per-run counts for the spread."""
    pooled = _count(sum(1 for x in lines if x["caught"]), len(lines))
    runs = sorted({x["run"] for x in lines})
    per_run = [sum(1 for x in lines if x["run"] == r and x["caught"]) for r in runs]
    cases = len({x["case"] for x in lines})
    return {**pooled, "cases": cases, "per_run": per_run}


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def study_b_metrics(
    lines: Sequence[dict], labels: dict[str, Label] | None = None
) -> dict[str, Any]:
    """The Study B metrics for one model's lines (one config, one model).

    Counts come with their totals. `per_run` lists each run's count in run
    order, which is the spread across runs. The false-alarm rate needs the
    adjudication labels: with `labels` it is added as `false_alarm` (see
    adjudication.false_alarms); without them only its inputs are reported,
    unmatched findings and all findings.
    """
    lines = list(lines)
    bugs = [x for x in lines if not x["is_clean"]]
    clean = [x for x in lines if x["is_clean"]]
    citations = {"checked": 0, "valid": 0}
    for x in lines:
        c = x["citations"]
        citations["checked"] += (
            c["files_checked"] + c["lines_checked"] + c["evidence_checked"]
        )
        citations["valid"] += c["files_valid"] + c["lines_valid"] + c["evidence_valid"]
    latencies = [x["latency_s"] for x in lines]
    costs = [x["cost_usd"] for x in lines]
    schema_fails = sum(1 for x in lines if x["schema_fail"])
    metrics = {
        "reviews": len(lines),
        "runs": len({x["run"] for x in lines}),
        "catch": _catch(bugs),
        "context_catch": _catch([x for x in bugs if x["needs_context"]]),
        "findings": sum(x["findings"] for x in lines),
        "unmatched_findings": sum(len(x["unmatched_findings"]) for x in lines),
        "clean_reviews_with_findings": _count(
            sum(1 for x in clean if x["findings"]), len(clean)
        ),
        "citation_validity": _count(citations["valid"], citations["checked"]),
        "schema_fail": _count(schema_fails, len(lines)),
        "repaired": _count(sum(1 for x in lines if x["repaired"]), schema_fails),
        "completed": _count(sum(1 for x in lines if x["completed"]), len(lines)),
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "tokens_in_mean": _mean([x["tokens_in"] for x in lines]),
        "tokens_out_mean": _mean([x["tokens_out"] for x in lines]),
        "cost_usd_mean": None if None in costs else _mean(costs),
        "cost_usd_total": None if None in costs else sum(costs),
    }
    if labels is not None:
        metrics["false_alarm"] = false_alarms(lines, labels)
    return metrics


def _fraction(count: dict[str, Any]) -> str:
    rate = count["rate"]
    pct = "n/a" if rate is None else f"{rate:.0%}"
    return f"{count['n']}/{count['total']} ({pct})"


def summarize(lines: Sequence[dict]) -> str:
    """A short text summary per model: counts next to percentages."""
    rows = []
    for name in dict.fromkeys(x["model_name"] for x in lines):
        m = study_b_metrics([x for x in lines if x["model_name"] == name])
        catch, context = m["catch"], m["context_catch"]
        cost = m["cost_usd_total"]
        cost_text = "unknown (no price set)" if cost is None else f"${cost:.4f}"
        p50, p95 = m["latency_p50_s"], m["latency_p95_s"]
        tokens = f"{m['tokens_in_mean']:.0f} / {m['tokens_out_mean']:.0f}"
        unmatched = f"{m['unmatched_findings']} unmatched, to adjudicate"
        repaired = _fraction(m["repaired"])
        rows += [
            f"{name}: {m['reviews']} reviews over {m['runs']} runs",
            f"  bug catch rate       {_fraction(catch)}  per run {catch['per_run']}",
            f"  context-dependent    {_fraction(context)}  per run "
            + str(context["per_run"]),
            f"  findings             {m['findings']} ({unmatched})",
            f"  clean with findings  {_fraction(m['clean_reviews_with_findings'])}",
            f"  citation validity    {_fraction(m['citation_validity'])}",
            f"  schema failures      {_fraction(m['schema_fail'])}, repaired {repaired}",
            f"  graph completion     {_fraction(m['completed'])}",
            f"  latency p50/p95      {p50:.2f}s / {p95:.2f}s",
            f"  tokens in/out mean   {tokens}",
            f"  cost total           {cost_text}",
        ]
    return "\n".join(rows)
