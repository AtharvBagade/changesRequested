import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from changesrequested.cli import app
from changesrequested.evals.adjudication import (
    check_labels,
    false_alarms,
    load_labels,
    read_results,
    unlabeled,
    unmatched_findings,
)
from changesrequested.evals.cases import EvalDataError
from changesrequested.evals.study_b import study_b_metrics

FIXTURES = Path(__file__).parent / "fixtures" / "report"
RESULTS = FIXTURES / "study_b"
LABELS = FIXTURES / "adjudication.jsonl"

runner = CliRunner()

GOOD = {
    "finding": "80d04fd7bdc4",
    "model_name": "claude-main",
    "case": "b01",
    "label": "valid",
    "note": "Real bug.",
}


def write(path: Path, *rows: dict) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def model_lines(name: str) -> list[dict]:
    return [x for x in read_results(RESULTS) if x["model_name"] == name]


# The format and loader.


def test_fixture_labels_load() -> None:
    labels = load_labels(LABELS)

    assert len(labels) == 6
    assert labels["80d04fd7bdc4"].label == "valid"
    assert labels["85812400682d"].label == "invalid"


def test_missing_file_means_nothing_labeled(tmp_path: Path) -> None:
    assert load_labels(tmp_path / "adjudication.jsonl") == {}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "extra"),
        ({"label": "maybe"}, "label"),
        ({"finding": "XYZ"}, "finding"),
        ({"note": ""}, "note"),
        ({"case": None}, "case"),
    ],
)
def test_bad_labels_are_rejected(tmp_path: Path, change: dict, message: str) -> None:
    path = write(tmp_path / "labels.jsonl", {**GOOD, **change})

    with pytest.raises(EvalDataError, match=message):
        load_labels(path)


def test_a_finding_labeled_twice_is_rejected(tmp_path: Path) -> None:
    path = write(tmp_path / "labels.jsonl", GOOD, {**GOOD, "label": "invalid"})

    with pytest.raises(EvalDataError, match="labeled twice"):
        load_labels(path)


# Listing unmatched findings.


def test_unmatched_findings_are_deduplicated_across_runs() -> None:
    findings = unmatched_findings(read_results(RESULTS))

    # 6 distinct ids; local-main's a21543646320 appears in all 3 runs of c01.
    assert len(findings) == 6
    assert [f.id for f in findings if f.model_name == "local-main"] == [
        "4641208d3f2d",
        "8f6b191ce84a",
        "a21543646320",
    ]


def test_unlabeled_lists_only_findings_without_a_label() -> None:
    findings = unmatched_findings(read_results(RESULTS))

    todo = unlabeled(findings, load_labels(LABELS))

    assert [(f.id, f.model_name, f.case) for f in todo] == [
        ("ea21a698f627", "claude-main", "c01")
    ]


def test_check_labels_returns_stale_ids_and_rejects_mismatches() -> None:
    findings = unmatched_findings(read_results(RESULTS))
    labels = load_labels(LABELS)

    assert check_labels(labels, findings) == ["0123456789ab"]

    wrong = labels["80d04fd7bdc4"].model_copy(update={"case": "b02"})
    with pytest.raises(EvalDataError, match="says claude-main/b02"):
        check_labels({**labels, wrong.finding: wrong}, findings)


# The false-alarm rate.


def test_false_alarms_count_only_invalid_labels() -> None:
    result = false_alarms(model_lines("claude-main"), load_labels(LABELS))

    assert result == {
        "invalid": {"n": 1, "total": 8, "rate": 1 / 8},
        "valid": {"n": 1, "total": 8, "rate": 1 / 8},
        "unlabeled": 1,
        "unmatched": 3,
        "provisional": True,
    }


def test_repeated_finding_counts_once_per_run() -> None:
    result = false_alarms(model_lines("local-main"), load_labels(LABELS))

    # 4641208d3f2d twice, 8f6b191ce84a once, a21543646320 three times.
    assert result["invalid"] == {"n": 6, "total": 7, "rate": 6 / 7}
    assert (result["unlabeled"], result["provisional"]) == (0, False)


def test_without_labels_nothing_is_a_false_alarm() -> None:
    result = false_alarms(model_lines("claude-main"), {})

    assert result["invalid"]["n"] == 0
    assert (result["unlabeled"], result["provisional"]) == (3, True)


def test_metrics_fold_in_labels_only_when_given() -> None:
    lines = model_lines("claude-main")

    assert "false_alarm" not in study_b_metrics(lines)
    assert study_b_metrics(lines, {})["false_alarm"]["unlabeled"] == 3


# The command.


def test_cli_lists_unlabeled_findings() -> None:
    result = runner.invoke(
        app,
        ["eval", "unlabeled", "--results", str(RESULTS), "--labels", str(LABELS)],
    )

    assert result.exit_code == 0, result.output
    assert (
        "ea21a698f627  claude-main  c01  src/structlog/stdlib.py:210  [low] "
        "Possible None dereference on record.exc_info."
    ) in result.output
    assert "80d04fd7bdc4" not in result.output
    assert "warning: label 0123456789ab matches no finding" in result.output
    assert "1 unlabeled of 6 unmatched findings" in result.output


def test_cli_reads_one_file_and_defaults_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "settings": {"results_dir": str(FIXTURES)},
                "models": [
                    {
                        "name": "m",
                        "provider": "mock",
                        "model": "mock-1",
                        "responses": "responses.json",
                    }
                ],
            }
        )
    )
    monkeypatch.setenv("CHREQ_CONFIG", str(config))
    monkeypatch.chdir(tmp_path)  # no evals/adjudication.jsonl here

    every = runner.invoke(app, ["eval", "unlabeled"])
    one = runner.invoke(
        app, ["eval", "unlabeled", "--results", str(RESULTS / "local-main.jsonl")]
    )

    assert every.exit_code == 0, every.output
    assert "6 unlabeled of 6 unmatched findings" in every.output
    assert one.exit_code == 0, one.output
    assert "3 unlabeled of 3 unmatched findings" in one.output


def test_cli_bad_labels_exit_1(tmp_path: Path) -> None:
    labels = write(tmp_path / "labels.jsonl", {**GOOD, "label": "maybe"})

    result = runner.invoke(
        app,
        ["eval", "unlabeled", "--results", str(RESULTS), "--labels", str(labels)],
    )

    assert result.exit_code == 1
    assert "error:" in result.output
