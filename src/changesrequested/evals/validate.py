"""Check retrieval cases and the seeded-bug manifest against a repo checkout."""

import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from changesrequested.evals.cases import (
    DiffCase,
    Edit,
    LineRange,
    parse_retrieval_cases,
    parse_seeded_bugs,
)
from changesrequested.evals.edits import build_diff, check_edits, read_lines


class Failure(NamedTuple):
    case_id: str
    message: str

    def __str__(self) -> str:
        return f"{self.case_id}: {self.message}"


class Report(NamedTuple):
    parsed: int  # records that parsed, whether or not they then passed
    failures: list[Failure]


def validate_cases_file(path: Path, repo: Path) -> Report:
    """Parse a retrieval cases file and check every case against repo."""
    cases, parse_failures = parse_retrieval_cases(path)
    failures = [Failure(*failure) for failure in parse_failures]
    for case in cases:
        for problem in check_ranges(repo, case.relevant):
            failures.append(Failure(case.id, f"relevant {problem}"))
        if isinstance(case, DiffCase):
            failures.extend(Failure(case.id, p) for p in check_patch(repo, case.edits))
    return Report(len(cases), failures)


def validate_bugs_file(path: Path, repo: Path) -> Report:
    """Parse a seeded-bug manifest and check every entry against repo."""
    bugs, parse_failures = parse_seeded_bugs(path)
    failures = [Failure(*failure) for failure in parse_failures]
    for bug in bugs:
        if bug.location is not None:
            for problem in check_ranges(repo, [bug.location]):
                failures.append(Failure(bug.id, f"location {problem}"))
        failures.extend(Failure(bug.id, p) for p in check_patch(repo, bug.edits))
    return Report(len(bugs), failures)


def check_ranges(repo: Path, ranges: Sequence[LineRange]) -> list[str]:
    """Problems with line ranges that do not exist in repo."""
    problems = []
    for item in ranges:
        start, end = item.lines
        lines = read_lines(repo, item.file)
        if lines is None:
            problems.append(f"{item.file}: file not found")
        elif end > len(lines):
            problems.append(
                f"{item.file}:{start}-{end}: beyond end of file ({len(lines)} lines)"
            )
    return problems


def check_patch(repo: Path, edits: Sequence[Edit]) -> list[str]:
    """Problems with the edits, or with applying the patch rebuilt from them."""
    problems = check_edits(repo, edits)
    if problems:
        return problems
    error = git_apply_check(repo, build_diff(repo, edits))
    return [f"rebuilt patch does not apply: {error}"] if error else []


def git_apply_check(repo: Path, diff: str) -> str | None:
    """None if `git apply --check` accepts diff at repo, else git's message."""
    with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False) as handle:
        handle.write(diff)
    patch = Path(handle.name)
    # Stop git from finding an enclosing repo above `repo` (such as this one
    # around tests/fixtures), where it would resolve paths from that repo's root
    # and silently skip every file outside the current directory.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(repo.resolve().parent)}
    try:
        result = subprocess.run(
            ["git", "apply", "--check", "--unidiff-zero", "--verbose", str(patch)],
            check=False,
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return "git is not installed"
    finally:
        patch.unlink()
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        return output.splitlines()[-1] if output else f"exit {result.returncode}"
    if "Skipped patch" in output:
        return output
    return None
