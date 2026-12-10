"""Per-node JSONL traces of a review run.

`traced` wraps a node at graph build time, so nodes do not know about tracing.
After each node runs, the wrapper writes one line per usage entry the node
added (one for most nodes; `analyze` adds a second, `analyze_repair`, when it
repairs). A node that runs twice in the retry loop writes lines twice.

Line fields: `run_id`, `step` (0-based line index in the run), `node`,
`input_hash`, `output`, `tokens_in`, `tokens_out`, `latency_s`, `cached`.

- `input_hash` is the SHA-256 of the canonical JSON (sorted keys, no spaces)
  of the whole input state except `usage`, whose latencies differ between
  otherwise identical runs. An `analyze_repair` line repeats its node's hash.
- `output` is the node's state update without `usage` (the usage fields are
  on the line already). Strings longer than `MAX_STRING_CHARS` (chunk texts,
  the diff in a hunk, the report) keep their first `MAX_STRING_CHARS`
  characters plus a `...[N chars]` marker giving the full length. The
  `analyze_repair` line has `output: null`; its result is in the `analyze`
  line's output.

Traces hold state only: no prompts, settings, environment or API keys.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from changesrequested.agent.state import NodeUsage, ReviewState

MAX_STRING_CHARS = 300
_UPDATE = TypeAdapter(dict[str, Any])  # dumps the update's models as JSON data

Update = dict[str, Any]
Node = Callable[[ReviewState], Update]


class Tracer:
    """Writes a run's trace lines to `path`, replacing any earlier file."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.step = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def record(self, node: str, state: ReviewState, update: Update) -> None:
        added = update.get("usage", state.usage)[len(state.usage) :]
        entries: list[NodeUsage] = added or [NodeUsage(node=node)]
        input_hash = hash_state(state)
        fields = {k: v for k, v in update.items() if k != "usage"}
        output = _truncate(_UPDATE.dump_python(fields, mode="json"))
        with self.path.open("a", encoding="utf-8") as f:
            for i, usage in enumerate(entries):
                line = {
                    "run_id": self.run_id,
                    "step": self.step,
                    "node": usage.node,
                    "input_hash": input_hash,
                    "output": output if i == 0 else None,
                    "tokens_in": usage.tokens_in,
                    "tokens_out": usage.tokens_out,
                    "latency_s": usage.latency_s,
                    "cached": usage.cached,
                }
                f.write(json.dumps(line) + "\n")
                self.step += 1


def traced(name: str, node: Node, tracer: Tracer) -> Node:
    """`node`, writing a trace line for each run of it."""

    def run(state: ReviewState) -> Update:
        update = node(state)
        tracer.record(name, state, update)
        return update

    return run


def hash_state(state: ReviewState) -> str:
    data = state.model_dump(mode="json", exclude={"usage"})
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _truncate(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_STRING_CHARS:
        return f"{value[:MAX_STRING_CHARS]}...[{len(value)} chars]"
    if isinstance(value, list):
        return [_truncate(v) for v in value]
    if isinstance(value, dict):
        return {k: _truncate(v) for k, v in value.items()}
    return value
