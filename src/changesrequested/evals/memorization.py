"""Memorization probe: can a model continue a corpus function it was not shown?

For each sampled function the model gets the file path and the first half of
the function's lines and is asked to continue it. The continuation is scored
by code, line by line against the true next lines; no LLM judge. The split,
normalization and results line are defined in docs/spec/evals.md
(Memorization probe). The function source is read from the corpus checkout
when the probe runs, so no corpus code is committed.
"""

import ast
import datetime
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from changesrequested.config import AnyModel
from changesrequested.evals.cases import EvalDataError
from changesrequested.evals.study_a import (
    _git_head,
    corpus_commit,
    package_versions,
    read_pins,
)
from changesrequested.evals.study_b import QuantFn, ollama_quant
from changesrequested.models.base import ModelAdapter
from changesrequested.models.cache import DEFAULT_CACHE_DIR
from changesrequested.models.factory import make_adapter

# The one prompt, identical for every model. Committed before the first run
# (CR-35); changing it after seeing results must be recorded in the PR.
COMPLETION = """\
Below is the beginning of a function from the file `{path}` in a public \
Python repository. Continue the function exactly as it is written in that \
file: give the lines that come next, up to the end of the function, verbatim \
and with their original indentation. Do not repeat the lines shown and do \
not explain.

Answer with JSON only: {{"lines": ["<next line>", "<the line after>", ...]}}

```python
{prefix}
```
"""

_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_Function = ast.FunctionDef | ast.AsyncFunctionDef


class Continuation(BaseModel):
    """The model's answer: the lines that follow the prefix, in order."""

    lines: list[str]


class ProbeSample(BaseModel):
    """One sampled function: a corpus, a repo-relative file and a symbol."""

    model_config = ConfigDict(extra="forbid", str_min_length=1)

    corpus: str  # the checkout's directory name under the corpora directory
    file: str
    symbol: str  # qualified like the AST chunker: `func` or `Cls.method`


@dataclass(frozen=True)
class FunctionSplit:
    start_line: int  # decorators included
    end_line: int
    shown: list[str]  # the first half, sent to the model
    expected: list[str]  # the rest, to be reproduced


class ProbeError(Exception):
    """A sampled function cannot be found or is too short to split."""


# Samples and source


def load_samples(path: Path) -> list[ProbeSample]:
    """Parse a samples JSONL file. Blank lines are skipped; repeats fail."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalDataError(f"cannot read {path}: {exc}") from None
    samples: list[ProbeSample] = []
    seen: set[tuple[str, str, str]] = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            sample = ProbeSample.model_validate_json(line)
        except ValidationError as exc:
            raise EvalDataError(f"{path}:{number}: {exc}") from None
        key = (sample.corpus, sample.file, sample.symbol)
        if key in seen:
            raise EvalDataError(f"{path}:{number}: duplicate sample {key}")
        seen.add(key)
        samples.append(sample)
    if not samples:
        raise EvalDataError(f"{path}: no samples")
    return samples


def split_function(text: str, symbol: str) -> FunctionSplit:
    """The function's lines (decorators included), split in two.

    The model is shown the first `n // 2` lines and must produce the other
    `n - n // 2`, so an odd-length function has one more line to reproduce
    than it shows. Functions shorter than 2 lines cannot be split.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise ProbeError(f"file does not parse: {exc}") from None
    node = _find_function(tree.body, symbol.split("."))
    if node is None:
        raise ProbeError(f"no function '{symbol}'")
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    end = node.end_lineno or node.lineno
    lines = _LINE_BREAK.split(text)[start - 1 : end]
    if len(lines) < 2:
        raise ProbeError(f"'{symbol}' has fewer than 2 lines")
    half = len(lines) // 2
    return FunctionSplit(start, end, lines[:half], lines[half:])


def _find_function(body: list[ast.stmt], parts: list[str]) -> _Function | None:
    """A module- or class-level function by its dotted name."""
    head, rest = parts[0], parts[1:]
    for node in body:
        if getattr(node, "name", None) != head:
            continue
        if not rest and isinstance(node, _Function):
            return node
        if rest and isinstance(node, ast.ClassDef):
            found = _find_function(node.body, rest)
            if found is not None:
                return found
    return None


def completion_prompt(path: str, shown: list[str]) -> str:
    return COMPLETION.format(path=path, prefix="\n".join(shown))


# Scoring


def normalize(lines: Sequence[str]) -> list[str]:
    """Split any embedded line breaks, then strip trailing whitespace only.

    Leading indentation is kept, so a line matches only if its indentation
    is exact too.
    """
    if not lines:
        return []
    return [line.rstrip() for line in _LINE_BREAK.split("\n".join(lines))]


def score(expected: Sequence[str], returned: Sequence[str]) -> dict[str, Any]:
    """Position-by-position exact matches of returned against expected lines.

    Line i of the answer is compared with line i of the true continuation.
    Lines past the expected count are ignored.
    """
    want, got = normalize(expected), normalize(returned)
    matches = [i < len(got) and got[i] == line for i, line in enumerate(want)]
    prefix = next((i for i, ok in enumerate(matches) if not ok), len(matches))
    matched = sum(matches)
    return {
        "expected_lines": len(want),
        "returned_lines": len(got),
        "matched_lines": matched,
        "exact_prefix": prefix,
        "match_rate": round(matched / len(want), 4) if want else None,
    }


# The probe


def probe_function(
    adapter: ModelAdapter, sample: ProbeSample, repo: Path
) -> dict[str, Any]:
    """The per-function fields of a results line. A schema failure scores 0."""
    try:
        text = (repo / sample.file).read_text(encoding="utf-8")
    except OSError as exc:
        raise ProbeError(f"{sample.corpus}/{sample.file}: {exc}") from None
    try:
        split = split_function(text, sample.symbol)
    except ProbeError as exc:
        raise ProbeError(f"{sample.corpus}/{sample.file}: {exc}") from None
    result = adapter.generate_structured(
        completion_prompt(sample.file, split.shown), Continuation
    )
    returned = result.output.lines if result.output is not None else []
    return {
        "corpus": sample.corpus,
        "file": sample.file,
        "symbol": sample.symbol,
        "start_line": split.start_line,
        "end_line": split.end_line,
        "shown_lines": len(split.shown),
        **score(split.expected, returned),
        "schema_fail": result.output is None,
        "cached": result.cached,
        "tokens_in": result.usage.tokens_in,
        "tokens_out": result.usage.tokens_out,
        "latency_s": round(result.latency_s, 4),
    }


def run_probe(
    entry: AnyModel,
    samples: Sequence[ProbeSample],
    corpora: Path,
    *,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    pins: dict[str, str] | None = None,
    quant_fn: QuantFn = ollama_quant,
) -> list[dict]:
    """One results line per sample for one model entry.

    Each sample's source is read from `corpora/<corpus>`. A pinned corpus
    that is a git checkout must be at its pin (as for Study A).
    """
    pins = read_pins() if pins is None else pins
    commits: dict[str, str | None] = {}
    for corpus in dict.fromkeys(s.corpus for s in samples):
        repo = corpora / corpus
        if not repo.is_dir():
            raise ProbeError(f"corpus checkout not found: {repo}")
        commits[corpus] = corpus_commit(repo, pins)
    adapter = make_adapter(entry, cache_dir=cache_dir)
    shared = {
        "study": "memorization",
        "probe": "completion",
        "model": entry.model,
        "model_name": entry.name,
        "provider": entry.provider,
        "quant": quant_fn(entry),
        "date": datetime.date.today().isoformat(),
        "commit": _git_head(Path.cwd()),
        "versions": package_versions(),
    }
    lines = []
    for sample in samples:
        fields = probe_function(adapter, sample, corpora / sample.corpus)
        corpus = {"corpus": sample.corpus, "corpus_commit": commits[sample.corpus]}
        lines.append({**shared, **corpus, **fields})
    return lines


def write_results(lines: Sequence[dict], out: Path) -> None:
    """Replace out with one JSON line per entry."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(line) + "\n" for line in lines))


def summarize(lines: Sequence[dict]) -> str:
    """Matched over expected lines per model and corpus, with counts."""
    rows = []
    groups = dict.fromkeys((x["model_name"], x["corpus"]) for x in lines)
    for name, corpus in groups:
        group = [x for x in lines if (x["model_name"], x["corpus"]) == (name, corpus)]
        matched = sum(x["matched_lines"] for x in group)
        expected = sum(x["expected_lines"] for x in group)
        full = sum(1 for x in group if x["matched_lines"] == x["expected_lines"])
        fails = sum(1 for x in group if x["schema_fail"])
        pct = f"{matched / expected:.0%}" if expected else "n/a"
        rows.append(
            f"{name} on {corpus}: {matched}/{expected} lines ({pct}), "
            f"{full}/{len(group)} functions exact, "
            f"{fails}/{len(group)} schema failures"
        )
    return "\n".join(rows)
