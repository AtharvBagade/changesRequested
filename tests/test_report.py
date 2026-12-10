import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.evals.report import (
    ReportError,
    load_study_a,
    render_readme,
    render_study_a,
    replace_block,
)
from changesrequested.evals.study_a import PINNED_PACKAGES, package_versions

FIXTURES = Path(__file__).parent / "fixtures" / "report"
README = FIXTURES / "README.md"
EXPECTED = FIXTURES / "expected_README.md"

runner = CliRunner()


def copy_results(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    shutil.copytree(FIXTURES / "study_a", results / "study_a")
    return results


def rewrite(path: Path, **changes: object) -> None:
    """Set fields on the first line of a results file."""
    lines = [json.loads(raw) for raw in path.read_text().splitlines()]
    lines[0].update(changes)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def block(text: str) -> str:
    return text.split("<!-- chreq:study-a:start -->")[1].split(
        "<!-- chreq:study-a:end -->"
    )[0]


def test_renders_fixture_results_into_expected_readme() -> None:
    rendered = render_readme(README.read_text(), FIXTURES)

    assert rendered == EXPECTED.read_text()


def test_rerun_on_same_results_is_byte_identical() -> None:
    once = render_readme(README.read_text(), FIXTURES)

    assert render_readme(once, FIXTURES) == once


def test_text_outside_markers_is_untouched() -> None:
    original = README.read_text()
    rendered = render_readme(original, FIXTURES)

    start = "<!-- chreq:study-a:start -->"
    end = "<!-- chreq:study-a:end -->"
    assert rendered.split(start)[0] == original.split(start)[0]
    assert rendered.split(end)[1] == original.split(end)[1]


def test_heldout_and_tuning_are_separate_tables_with_counts() -> None:
    text = block(render_readme(README.read_text(), FIXTURES))
    heldout, tuning = text.split("#### Tuning cases")

    assert "#### Held-out cases" in heldout
    # A1 held-out: hits at ranks none, 6, 1; recall 0+1+1 of 1+2+1.
    assert "| A1 | naive | vector | 3 | 1/3 (33%) | 2/3 (67%) | 0.39 | 2/4 (50%) |" in (
        heldout
    )
    # A1 tuning: hits at ranks 2 and none.
    assert "| A1 | naive | vector | 2 | 1/2 (50%) | 1/2 (50%) | 0.25 | 1/3 (33%) |" in (
        tuning
    )


def test_missing_configs_are_shown_not_dropped() -> None:
    text = block(render_readme(README.read_text(), FIXTURES))

    for name in ("A3", "A4", "A6"):
        assert text.count(f"| {name} |") == 2
    assert "| A3 | ast | bm25 | missing |" in text


def test_pinned_versions_are_printed_above_the_tables() -> None:
    text = block(render_readme(README.read_text(), FIXTURES))
    pins, _ = text.split("#### Held-out cases")

    assert "structlog at `abc123def456`" in pins
    assert "Embedding model: `fake/embedder`" in pins
    assert "Reranker (A5): `fake/reranker`" in pins
    assert "sentence-transformers 6.3.0" in pins
    assert "torch 2.15.0" in pins


def test_reranker_is_left_out_without_a5(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    (results / "study_a" / "A5.jsonl").unlink()

    text = render_study_a(load_study_a(results))

    assert "Reranker" not in text
    assert "| A5 | ast | hybrid_rerank | missing |" in text


def test_no_results_renders_a_placeholder(tmp_path: Path) -> None:
    assert render_study_a(load_study_a(tmp_path)) == "_No Study A results yet._\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_model", "other/embedder"),
        ("corpus_commit", "fff000"),
        ("versions", {"python": "3.12.0"}),
    ],
)
def test_disagreeing_pins_fail(tmp_path: Path, field: str, value: object) -> None:
    results = copy_results(tmp_path)
    rewrite(results / "study_a" / "A2.jsonl", **{field: value})

    with pytest.raises(ReportError, match=f"disagree on '{field}'"):
        render_readme(README.read_text(), results)


def test_lines_without_versions_fail(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    path = results / "study_a" / "A1.jsonl"
    lines = [json.loads(raw) for raw in path.read_text().splitlines()]
    for line in lines:
        del line["versions"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    with pytest.raises(ReportError, match="lack 'versions'"):
        render_readme(README.read_text(), results)


def test_line_from_another_config_fails(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    rewrite(results / "study_a" / "A1.jsonl", config="A2")

    with pytest.raises(ReportError, match="not Study A A1"):
        load_study_a(results)


@pytest.mark.parametrize(
    "text",
    [
        "no markers\n",
        "<!-- chreq:study-a:start -->\nonly a start\n",
        "<!-- chreq:study-a:end -->\n<!-- chreq:study-a:start -->\n",
        "<!-- chreq:study-a:start -->\n" + "<!-- chreq:study-a:end -->\n" * 2,
    ],
)
def test_bad_markers_fail(text: str) -> None:
    with pytest.raises(ReportError):
        replace_block(text, "study-a", "table\n")


def test_package_versions_records_python_and_pinned_packages() -> None:
    versions = package_versions()

    assert set(versions) == {"python", *PINNED_PACKAGES}
    assert versions["python"]


# The command.


def test_cli_writes_readme_and_check_passes(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    shutil.copy(README, readme)
    args = ["report", "--results", str(FIXTURES), "--readme", str(readme)]

    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert readme.read_bytes() == EXPECTED.read_bytes()

    second = runner.invoke(app, args)
    assert second.exit_code == 0
    assert readme.read_bytes() == EXPECTED.read_bytes()

    check = runner.invoke(app, [*args, "--check"])
    assert check.exit_code == 0


def test_cli_check_fails_on_stale_readme_and_writes_nothing(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    shutil.copy(README, readme)

    result = runner.invoke(
        app,
        ["report", "--results", str(FIXTURES), "--readme", str(readme), "--check"],
    )

    assert result.exit_code == 1
    assert "out of date" in result.output
    assert readme.read_bytes() == README.read_bytes()


def test_cli_missing_markers_writes_nothing(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# No markers here\n")

    result = runner.invoke(
        app, ["report", "--results", str(FIXTURES), "--readme", str(readme)]
    )

    assert result.exit_code == 1
    assert "chreq:study-a:start" in result.output
    assert readme.read_text() == "# No markers here\n"
