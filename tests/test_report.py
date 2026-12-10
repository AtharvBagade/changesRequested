import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.evals.report import (
    ReportError,
    load_study_a,
    load_study_b,
    render_readme,
    render_study_a,
    render_study_b,
    replace_block,
)
from changesrequested.evals.study_a import PINNED_PACKAGES, package_versions

FIXTURES = Path(__file__).parent / "fixtures" / "report"
README = FIXTURES / "README.md"
EXPECTED = FIXTURES / "expected_README.md"
LABELS = FIXTURES / "adjudication.jsonl"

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
    rendered = render_readme(README.read_text(), FIXTURES, LABELS)

    assert rendered == EXPECTED.read_text()


def test_rerun_on_same_results_is_byte_identical() -> None:
    once = render_readme(README.read_text(), FIXTURES, LABELS)

    assert render_readme(once, FIXTURES, LABELS) == once


def test_text_outside_markers_is_untouched() -> None:
    original = README.read_text()
    rendered = render_readme(original, FIXTURES, LABELS)

    def outside(text: str) -> list[str]:
        head, rest = text.split("<!-- chreq:study-a:start -->")
        between = rest.split("<!-- chreq:study-a:end -->")[1]
        middle, rest = between.split("<!-- chreq:study-b:start -->")
        return [head, middle, rest.split("<!-- chreq:study-b:end -->")[1]]

    assert outside(rendered) == outside(original)


def test_heldout_and_tuning_are_separate_tables_with_counts() -> None:
    text = block(render_readme(README.read_text(), FIXTURES, LABELS))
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
    text = block(render_readme(README.read_text(), FIXTURES, LABELS))

    for name in ("A3", "A4", "A6"):
        assert text.count(f"| {name} |") == 2
    assert "| A3 | ast | bm25 | missing |" in text


def test_pinned_versions_are_printed_above_the_tables() -> None:
    text = block(render_readme(README.read_text(), FIXTURES, LABELS))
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
        render_readme(README.read_text(), results, LABELS)


def test_lines_without_versions_fail(tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    path = results / "study_a" / "A1.jsonl"
    lines = [json.loads(raw) for raw in path.read_text().splitlines()]
    for line in lines:
        del line["versions"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    with pytest.raises(ReportError, match="lack 'versions'"):
        render_readme(README.read_text(), results, LABELS)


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
    args = [
        "report", "--results", str(FIXTURES), "--readme", str(readme),
        "--labels", str(LABELS),
    ]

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


# Study B.


def study_b_block(text: str) -> str:
    return text.split("<!-- chreq:study-b:start -->")[1].split(
        "<!-- chreq:study-b:end -->"
    )[0]


def copy_study_b(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    shutil.copytree(FIXTURES / "study_b", results / "study_b")
    return results


def study_b_lines(path: Path) -> list[dict]:
    return [json.loads(raw) for raw in path.read_text().splitlines()]


def write_lines(path: Path, lines: list[dict]) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_study_b_rows_have_counts_spread_and_false_alarms() -> None:
    text = study_b_block(render_readme(README.read_text(), FIXTURES, LABELS))

    # claude-main: bugs caught 5 of 6 reviews (runs 1, 2, 2 of 2); 8 findings,
    # 1 unmatched labeled invalid, 1 valid, 1 unlabeled.
    assert (
        "| `claude-fixture-1` | – | 5/6 (83%) | 1, 2, 2 of 2 | 2/3 (67%) "
        "| 0, 1, 1 of 1 | 1/8 (12%) provisional | 1 of 3 unmatched | 1/8 (12%) |"
    ) in text
    # local-main: every unmatched finding is labeled, so the rate is final.
    assert (
        "| `qwen-fixture:30b` | Q4_K_M | 1/6 (17%) | 0, 1, 0 of 2 | 0/3 (0%) "
        "| 0, 0, 0 of 1 | 6/7 (86%) | 0 of 6 unmatched | 0/7 (0%) |"
    ) in text
    assert "| 2/9 (22%) | 1/2 (50%) | 8/9 (89%) |" in text
    assert "significant" not in text.lower()


def test_study_b_pins_are_printed_above_the_table() -> None:
    text = study_b_block(render_readme(README.read_text(), FIXTURES, LABELS))
    pins = text.split("| Model |")[0]

    assert "structlog at `abc123def456`" in pins
    assert "Retrieval config: `ast-hybrid`" in pins
    assert "torch 2.15.0" in pins
    assert "claude-main: `claude-fixture-1` (anthropic), quant –, 3 runs" in pins
    assert "local-main: `qwen-fixture:30b` (ollama), quant Q4_K_M" in pins
    assert "on 2026-12-04 at `4444444`" in pins


def test_unlabeled_findings_are_not_counted_as_false_alarms(tmp_path: Path) -> None:
    no_labels = tmp_path / "absent.jsonl"
    text = study_b_block(render_readme(README.read_text(), FIXTURES, no_labels))

    assert "| 0/8 (0%) provisional | 3 of 3 unmatched |" in text
    assert "| 0/7 (0%) provisional | 6 of 6 unmatched |" in text
    assert "match no finding" not in text


def test_stale_labels_are_reported() -> None:
    text = study_b_block(render_readme(README.read_text(), FIXTURES, LABELS))

    assert "match no finding in these results (1): `0123456789ab`." in text


def test_label_for_the_wrong_model_fails(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    rows = study_b_lines(LABELS)
    rows[0]["model_name"] = "local-main"
    write_lines(labels, rows)

    with pytest.raises(ReportError, match="but that finding is claude-main/b01"):
        render_readme(README.read_text(), FIXTURES, labels)


def test_no_study_b_results_renders_a_placeholder(tmp_path: Path) -> None:
    assert render_study_b(load_study_b(tmp_path), {}) == "_No Study B results yet._\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [("corpus_commit", "fff000"), ("config", "naive-hybrid"), ("date", "2026-12-05")],
)
def test_study_b_disagreeing_pins_fail(
    tmp_path: Path, field: str, value: object
) -> None:
    results = copy_study_b(tmp_path)
    path = results / "study_b" / "local-main.jsonl"
    lines = study_b_lines(path)
    lines[0][field] = value
    write_lines(path, lines)

    with pytest.raises(ReportError, match=f"disagree on '{field}'"):
        render_study_b(load_study_b(results), {})


def test_study_b_duplicate_run_fails(tmp_path: Path) -> None:
    results = copy_study_b(tmp_path)
    path = results / "study_b" / "local-main.jsonl"
    write_lines(path, [*study_b_lines(path), study_b_lines(path)[0]])

    with pytest.raises(ReportError, match="local-main b01 run 1 twice"):
        load_study_b(results)


def test_study_b_lines_from_one_out_file_group_by_model(tmp_path: Path) -> None:
    results = tmp_path / "results"
    (results / "study_b").mkdir(parents=True)
    every = [
        line
        for name in ("local-main", "claude-main")
        for line in study_b_lines(FIXTURES / "study_b" / f"{name}.jsonl")
    ]
    write_lines(results / "study_b" / "all.jsonl", every)

    assert render_study_b(load_study_b(results), {}) == render_study_b(
        load_study_b(FIXTURES), {}
    )
