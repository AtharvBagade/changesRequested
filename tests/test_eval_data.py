import os
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.evals.cases import (
    DiffCase,
    Edit,
    EvalDataError,
    QuestionCase,
    SeededBug,
    load_retrieval_cases,
    load_seeded_bugs,
)
from changesrequested.evals.edits import EditError, build_diff, check_edits
from changesrequested.evals.validate import (
    git_apply_check,
    validate_bugs_file,
    validate_cases_file,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPO = FIXTURES / "eval_repo"
DATA = FIXTURES / "eval_data"
INV = "shelf/inventory.py"

runner = CliRunner()


def _apply(repo: Path, diff: str, tmp_path: Path, zero_context: bool = True) -> Path:
    """Apply diff with git to a copy of repo and return the copy.

    With zero_context=False the diff must apply as a normal diff, without
    `--unidiff-zero`.
    """
    copy = tmp_path / "repo"
    shutil.copytree(repo, copy)
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    flags = ["--unidiff-zero"] if zero_context else []
    subprocess.run(
        ["git", "apply", *flags, "-"],
        cwd=copy,
        env=env,
        input=diff,
        text=True,
        check=True,
    )
    return copy


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


# Loaders


def test_loads_valid_retrieval_cases() -> None:
    cases = load_retrieval_cases(DATA / "cases_valid.jsonl")

    assert [case.id for case in cases] == ["c01", "c02", "c03", "c04"]
    assert isinstance(cases[0], DiffCase)
    assert isinstance(cases[2], QuestionCase)
    assert cases[0].relevant[0].lines == (24, 28)
    assert cases[0].split == "heldout"


def test_loads_valid_manifest_with_clean_diff() -> None:
    bugs = load_seeded_bugs(DATA / "manifest_valid.jsonl")

    by_id = {bug.id: bug for bug in bugs}
    assert not by_id["b02"].is_clean
    assert by_id["b02"].context_symbols == ["shelf/pricing.py::total"]
    assert by_id["k01"].is_clean
    assert by_id["k01"].location is None


def test_loader_raises_on_invalid_records() -> None:
    with pytest.raises(EvalDataError, match="x04"):
        load_retrieval_cases(DATA / "cases_invalid.jsonl")


def test_loader_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvalDataError, match="cannot read"):
        load_seeded_bugs(tmp_path / "nope.jsonl")


@pytest.mark.parametrize(
    "fields",
    [
        {"old": ["x"], "new": ["x"]},
        {"old": ["a\nb"], "new": []},
        {"file": "/etc/passwd"},
        {"file": "../outside.py"},
        {"line": 0},
    ],
)
def test_edit_rejects_malformed_values(fields: dict) -> None:
    base = {"file": INV, "line": 1, "old": ["a"], "new": ["b"]}
    with pytest.raises(ValidationError):
        Edit.model_validate({**base, **fields})


def test_clean_diff_cannot_need_context() -> None:
    with pytest.raises(ValidationError, match="clean diff"):
        SeededBug.model_validate(
            {
                "id": "k9",
                "edits": [{"file": INV, "line": 1, "old": ["a"], "new": ["b"]}],
                "bug_type": None,
                "location": None,
                "needs_context": True,
                "description": "clean",
            }
        )


# Builder


def test_builds_zero_context_hunk() -> None:
    edit = Edit(
        file=INV,
        line=26,
        old=["        if item.quantity < quantity:"],
        new=["        if item.quantity <= quantity:"],
    )

    assert build_diff(REPO, [edit]) == (
        f"diff --git a/{INV} b/{INV}\n"
        f"--- a/{INV}\n"
        f"+++ b/{INV}\n"
        "@@ -26 +26 @@\n"
        "-        if item.quantity < quantity:\n"
        "+        if item.quantity <= quantity:\n"
    )


def test_multiple_edits_in_one_file_compose(tmp_path: Path) -> None:
    case = load_retrieval_cases(DATA / "cases_valid.jsonl")[1]
    assert isinstance(case, DiffCase)

    patched = _apply(REPO, build_diff(REPO, case.edits), tmp_path)

    original = _lines(REPO / INV)
    expected = (
        original[:24]
        + [
            "        if quantity <= 0:",
            '            raise ValueError("quantity must be positive")',
        ]
        + original[24:27]
        + ["        item.quantity = item.quantity - quantity"]
        + original[28:]
    )
    assert _lines(patched / INV) == expected
    assert "return int(" in (patched / "shelf/pricing.py").read_text()


def test_insert_and_delete_hunk_headers(tmp_path: Path) -> None:
    edits = [
        Edit(file=INV, line=1, old=[], new=["# header"]),
        Edit(
            file=INV,
            line=21,
            old=["        else:", "            item.quantity += quantity"],
            new=[],
        ),
        Edit(file=INV, line=36, old=[], new=["", "# footer"]),
    ]

    diff = build_diff(REPO, edits)

    assert "@@ -0,0 +1 @@\n" in diff
    assert "@@ -21,2 +21,0 @@\n" in diff
    assert "@@ -35,0 +35,2 @@\n" in diff
    lines = _lines(_apply(REPO, diff, tmp_path) / INV)
    assert lines[0] == "# header"
    assert lines[-2:] == ["", "# footer"]
    assert len(lines) == 35 + 1 - 2 + 2


def test_build_diff_raises_on_mismatch() -> None:
    edit = Edit(file=INV, line=1, old=["not the docstring"], new=["x"])

    with pytest.raises(EditError, match="old lines do not match"):
        build_diff(REPO, [edit])


def test_edits_at_end_of_file_without_final_newline(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("one\ntwo")

    assert (
        check_edits(tmp_path, [Edit(file="a.py", line=1, old=["one"], new=["1"])]) == []
    )
    problems = check_edits(
        tmp_path, [Edit(file="a.py", line=2, old=["two"], new=["2"])]
    )
    assert problems == ["a.py:2: touches the end of a file with no final newline"]


def test_context_lines_surround_the_hunk(tmp_path: Path) -> None:
    edit = Edit(
        file=INV,
        line=26,
        old=["        if item.quantity < quantity:"],
        new=["        if item.quantity <= quantity:"],
    )

    diff = build_diff(REPO, [edit], context=3)

    assert diff == (
        f"diff --git a/{INV} b/{INV}\n"
        f"--- a/{INV}\n"
        f"+++ b/{INV}\n"
        "@@ -23,7 +23,7 @@\n"
        " \n"
        "     def remove(self, sku: str, quantity: int) -> None:\n"
        "         item = self.items[sku]\n"
        "-        if item.quantity < quantity:\n"
        "+        if item.quantity <= quantity:\n"
        '             raise ValueError(f"only {item.quantity} of {sku} left")\n'
        "         item.quantity -= quantity\n"
        " \n"
    )
    patched = _apply(REPO, diff, tmp_path, zero_context=False)
    assert _lines(patched / INV)[25] == "        if item.quantity <= quantity:"


def test_close_edits_merge_into_one_hunk(tmp_path: Path) -> None:
    case = load_retrieval_cases(DATA / "cases_valid.jsonl")[1]
    assert isinstance(case, DiffCase)

    diff = build_diff(REPO, case.edits, context=3)

    inventory_part = diff.split("diff --git")[1]
    assert inventory_part.count("@@ -") == 1  # edits at 25 and 28 are 2 apart
    assert "@@ -22,10 +22,12 @@\n" in inventory_part
    with_context = _apply(REPO, diff, tmp_path / "a", zero_context=False)
    zero_context = _apply(REPO, build_diff(REPO, case.edits), tmp_path / "b")
    for file in (INV, "shelf/pricing.py"):
        assert _lines(with_context / file) == _lines(zero_context / file)


def test_distant_edits_stay_separate_hunks_and_compose(tmp_path: Path) -> None:
    edits = [
        Edit(file=INV, line=1, old=[], new=["# header"]),
        Edit(
            file=INV,
            line=21,
            old=["        else:", "            item.quantity += quantity"],
            new=[],
        ),
        Edit(file=INV, line=36, old=[], new=["", "# footer"]),
    ]

    diff = build_diff(REPO, edits, context=3)

    assert diff.count("@@ -") == 3
    assert "@@ -1,3 +1,4 @@\n" in diff  # context clamped at the top of the file
    assert "@@ -18,8 +19,6 @@\n" in diff
    assert "@@ -33,3 +32,5 @@\n" in diff  # and at the bottom
    patched = _apply(REPO, diff, tmp_path / "a", zero_context=False)
    expected = _apply(REPO, build_diff(REPO, edits), tmp_path / "b")
    assert _lines(patched / INV) == _lines(expected / INV)


def test_context_reaching_a_missing_final_newline_applies(tmp_path: Path) -> None:
    repo = tmp_path / "src"
    repo.mkdir()
    (repo / "a.py").write_text("one\ntwo\nthree")

    diff = build_diff(repo, [Edit(file="a.py", line=1, old=["one"], new=["1"])], 3)

    assert diff.endswith(" three\n\\ No newline at end of file\n")
    patched = _apply(repo, diff, tmp_path / "out", zero_context=False)
    assert (patched / "a.py").read_text() == "1\ntwo\nthree"


def test_negative_context_raises() -> None:
    edit = Edit(file=INV, line=1, old=[], new=["x"])

    with pytest.raises(ValueError, match="context"):
        build_diff(REPO, [edit], context=-1)


def test_same_start_line_is_an_overlap() -> None:
    edits = [
        Edit(file=INV, line=3, old=[], new=["a"]),
        Edit(file=INV, line=3, old=[], new=["b"]),
    ]

    assert check_edits(REPO, edits) == [
        f"{INV}:3: overlaps the previous edit in this file"
    ]


# Validator


def test_valid_files_pass() -> None:
    assert validate_cases_file(DATA / "cases_valid.jsonl", REPO).failures == []
    assert validate_bugs_file(DATA / "manifest_valid.jsonl", REPO).failures == []


def test_cases_validator_reports_every_failure_with_id() -> None:
    report = validate_cases_file(DATA / "cases_invalid.jsonl", REPO)

    found = {(failure.case_id, failure.message) for failure in report.failures}
    assert found == {
        ("x01", "duplicate id (line 7)"),
        ("x01", f"{INV}:26: old lines do not match the checkout"),
        ("x02", f"relevant {INV}:30-40: beyond end of file (35 lines)"),
        ("x03", "relevant shelf/missing.py: file not found"),
        ("x03", "shelf/pricing.py:99: beyond end of file (12 lines)"),
        ("x04", "split: Input should be 'tuning' or 'heldout'"),
        ("x04", "edits: Field required"),
        ("x05", f"{INV}:26: overlaps the previous edit in this file"),
    }


def test_bugs_validator_reports_every_failure_with_id() -> None:
    report = validate_bugs_file(DATA / "manifest_invalid.jsonl", REPO)

    ids = sorted(failure.case_id for failure in report.failures)
    assert ids == ["y01", "y02", "y03", "y04"]
    messages = {failure.case_id: failure.message for failure in report.failures}
    assert "beyond end of file" in messages["y01"]
    assert "both be set or both be null" in messages["y02"]
    assert "old lines do not match" in messages["y03"]
    assert messages["y04"] == "shelf/orders.py: file not found"


def test_git_apply_check_rejects_a_patch_that_does_not_apply() -> None:
    bad = (
        f"diff --git a/{INV} b/{INV}\n--- a/{INV}\n+++ b/{INV}\n"
        "@@ -2 +2 @@\n-this line is not there\n+x\n"
    )

    assert git_apply_check(REPO, bad) is not None
    good = bad.replace("-this line is not there", "-")
    assert git_apply_check(REPO, good) is None


# CLI


def _validate(*args: str):
    return runner.invoke(app, ["data", "validate", "--repo", str(REPO), *args])


def test_cli_passes_valid_files() -> None:
    result = _validate("--cases", str(DATA / "cases_valid.jsonl"))
    assert result.exit_code == 0
    assert "4 records ok" in result.output

    result = _validate("--bugs", str(DATA / "manifest_valid.jsonl"))
    assert result.exit_code == 0


def test_cli_prints_one_line_per_failure() -> None:
    result = _validate("--bugs", str(DATA / "manifest_invalid.jsonl"))

    assert result.exit_code == 1
    for case_id in ("y01", "y02", "y03", "y04"):
        assert f"{case_id}: " in result.output


def test_cli_needs_exactly_one_file() -> None:
    assert _validate().exit_code == 2
    both = _validate(
        "--cases",
        str(DATA / "cases_valid.jsonl"),
        "--bugs",
        str(DATA / "manifest_valid.jsonl"),
    )
    assert both.exit_code == 2
