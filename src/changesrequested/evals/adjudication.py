"""Adjudication labels for Study B's unmatched findings, and the false-alarm rate.

The format is defined in docs/spec/evals.md (Adjudication). Each line of
`evals/adjudication.jsonl` labels one unmatched finding, by its stable id, as
a real extra bug (valid) or a false alarm (invalid). This module reads only
results lines and labels, so it loads no model or graph code.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, TypeAdapter

from changesrequested.evals.cases import EvalDataError, _parse_jsonl, _Record, _strict

DEFAULT_LABELS = Path("evals/adjudication.jsonl")


class Label(_Record):
    """One adjudicated finding. `finding` is the results line's finding id."""

    finding: str = Field(pattern=r"^[0-9a-f]{12}$")
    model_name: str = Field(min_length=1)
    case: str = Field(min_length=1)
    label: Literal["valid", "invalid"]
    note: str = Field(min_length=1)


_LABEL_ADAPTER: TypeAdapter[Label] = TypeAdapter(Label)


def load_labels(path: Path) -> dict[str, Label]:
    """Finding id -> label. A missing file means nothing is labeled yet.

    Raises EvalDataError for a line that does not parse or a finding labeled
    twice.
    """
    if not path.exists():
        return {}
    records = _strict(path, *_parse_jsonl(path, _LABEL_ADAPTER))
    labels: dict[str, Label] = {}
    for record in records:
        if record.finding in labels:
            raise EvalDataError(f"{path}: finding {record.finding} is labeled twice")
        labels[record.finding] = record
    return labels


# Study B results files.


def read_results(path: Path) -> list[dict]:
    """Study B lines from one JSONL file, or every *.jsonl in a directory."""
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
    elif path.is_file():
        files = [path]
    else:
        raise EvalDataError(f"results not found: {path}")
    lines = []
    for file in files:
        for raw in file.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            line = json.loads(raw)
            if line.get("study") != "B":
                raise EvalDataError(f"{file} holds a line that is not Study B")
            lines.append(line)
    return lines


@dataclass(frozen=True)
class UnmatchedFinding:
    id: str
    model_name: str
    case: str
    file: str
    line: int
    severity: str
    claim: str


def unmatched_findings(lines: Iterable[dict]) -> list[UnmatchedFinding]:
    """Every unmatched finding once (repeats across runs share an id), sorted."""
    found: dict[str, UnmatchedFinding] = {}
    for line in lines:
        for f in line["unmatched_findings"]:
            found.setdefault(
                f["id"],
                UnmatchedFinding(
                    id=f["id"],
                    model_name=line["model_name"],
                    case=line["case"],
                    file=f["file"],
                    line=f["line"],
                    severity=f["severity"],
                    claim=f["claim"],
                ),
            )
    return sorted(
        found.values(), key=lambda f: (f.model_name, f.case, f.file, f.line, f.id)
    )


def check_labels(
    labels: dict[str, Label], findings: Sequence[UnmatchedFinding]
) -> list[str]:
    """Ids of labels that match no unmatched finding in these results, sorted.

    Raises EvalDataError when a label's model or case disagrees with the
    finding its id points at.
    """
    by_id = {f.id: f for f in findings}
    for label in labels.values():
        finding = by_id.get(label.finding)
        if finding is None:
            continue
        if (label.model_name, label.case) != (finding.model_name, finding.case):
            raise EvalDataError(
                f"label for {label.finding} says {label.model_name}/{label.case}, "
                f"but that finding is {finding.model_name}/{finding.case}"
            )
    return sorted(set(labels) - set(by_id))


def unlabeled(
    findings: Sequence[UnmatchedFinding], labels: dict[str, Label]
) -> list[UnmatchedFinding]:
    return [f for f in findings if f.id not in labels]


# The false-alarm rate.


def _count(n: int, total: int) -> dict[str, Any]:
    return {"n": n, "total": total, "rate": n / total if total else None}


def false_alarms(lines: Sequence[dict], labels: dict[str, Label]) -> dict[str, Any]:
    """The false-alarm rate for one model's lines, pooled over runs.

    `invalid` counts unmatched findings labeled invalid over all verified
    findings; `valid` counts unmatched findings labeled valid (real extra
    bugs) over the same total. Unmatched findings without a label are counted
    in `unlabeled`, never as false alarms, and while any remain the rate is
    `provisional`. A finding repeated in several runs counts once per run.
    """
    total = sum(line["findings"] for line in lines)
    counts = {"valid": 0, "invalid": 0, "unlabeled": 0}
    for line in lines:
        for f in line["unmatched_findings"]:
            label = labels.get(f["id"])
            counts[label.label if label else "unlabeled"] += 1
    return {
        "invalid": _count(counts["invalid"], total),
        "valid": _count(counts["valid"], total),
        "unlabeled": counts["unlabeled"],
        "unmatched": sum(counts.values()),
        "provisional": counts["unlabeled"] > 0,
    }
