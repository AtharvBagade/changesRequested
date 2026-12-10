"""Command-line entry point for chreq."""

import time
import uuid
from pathlib import Path
from typing import Annotated, Literal

import typer
from dotenv import load_dotenv

from changesrequested.config import (
    AnyModel,
    CloudModel,
    Config,
    ConfigError,
    LocalModel,
    endpoint_reachable,
    read_config,
)
from changesrequested.evals import adjudication, study_a
from changesrequested.evals.adjudication import DEFAULT_LABELS
from changesrequested.evals.cases import (
    EvalDataError,
    load_retrieval_cases,
    load_seeded_bugs,
)
from changesrequested.evals.edits import EditError
from changesrequested.evals.report import ReportError, render_readme
from changesrequested.evals.validate import validate_bugs_file, validate_cases_file
from changesrequested.indexing.build import build_index
from changesrequested.indexing.chunkers import CHUNKERS

app = typer.Typer(
    help="Review a code diff using retrieval over the surrounding repo.",
    context_settings={"help_option_names": ["-h", "--help"]},
    no_args_is_help=True,
)
config_app = typer.Typer(help="Inspect config.yaml.", no_args_is_help=True)
app.add_typer(config_app, name="config")
data_app = typer.Typer(help="Check labeled eval data.", no_args_is_help=True)
app.add_typer(data_app, name="data")
eval_app = typer.Typer(help="Run the retrieval or review evals.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
probe_app = typer.Typer(help="Probe models for memorized corpus code.", no_args_is_help=True)
app.add_typer(probe_app, name="probe")


@app.callback()
def main() -> None:
    # Keys in ./.env fill in env vars that are not already set.
    load_dotenv(Path(".env"))


@app.command()
def index(
    path: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="Repo to index.")
    ],
    chunker: Annotated[
        str, typer.Option(help=f"One of: {', '.join(CHUNKERS)}.")
    ] = "naive",
) -> None:
    """Chunk and embed a target repo into indexes/<repo>/<chunker>/."""
    if chunker not in CHUNKERS:
        typer.echo(f"error: unknown chunker '{chunker}'", err=True)
        raise typer.Exit(code=1)
    try:
        settings = read_config().settings
        started = time.perf_counter()
        directory, chunks = build_index(path, chunker, settings)
    except (ConfigError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    files = len({chunk.file for chunk in chunks})
    seconds = time.perf_counter() - started
    typer.echo(
        f"indexed {len(chunks)} chunks from {files} files into {directory} "
        f"in {seconds:.1f}s"
    )


@app.command()
def review(
    diff: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Unified diff file.")
    ],
    repo: Annotated[
        Path,
        typer.Option(
            exists=True, file_okay=False, help="Checkout the diff applies to."
        ),
    ],
    model: Annotated[str, typer.Option(help="Model name from config.yaml.")],
    chunker: Annotated[
        str, typer.Option(help=f"Index to use, one of: {', '.join(CHUNKERS)}.")
    ] = "ast",
    output_format: Annotated[
        Literal["markdown", "json"],
        typer.Option("--format", help="markdown or json."),
    ] = "markdown",
    trace: Annotated[
        Path | None,
        typer.Option(dir_okay=False, help="Write a per-node JSONL trace here."),
    ] = None,
    no_retrieval: Annotated[
        bool,
        typer.Option(
            "--no-retrieval",
            help="Review on an empty context: no retrieval, no grading, no index.",
        ),
    ] = False,
) -> None:
    """Review a diff against an indexed repo and print the report."""
    # Imported here so other commands start without loading LangGraph.
    from changesrequested.agent.graph import (
        IndexNotFoundError,
        load_context,
        run_review,
    )
    from changesrequested.agent.trace import Tracer
    from changesrequested.models.factory import make_adapter

    if chunker not in CHUNKERS:
        typer.echo(f"error: unknown chunker '{chunker}'", err=True)
        raise typer.Exit(code=1)
    try:
        config = read_config()
        adapter = make_adapter(config.get_model(model))
        ctx, index_id = load_context(
            repo,
            chunker,
            config.settings,
            adapter,
            output_format,
            retrieval=not no_retrieval,
        )
    except (ConfigError, IndexNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if trace is not None:
        ctx.tracer = Tracer(trace, run_id=uuid.uuid4().hex[:12])
    state = run_review(ctx, diff.read_text(encoding="utf-8"), index_id)
    typer.echo(state.report, nl=False)


@eval_app.command("retrieval")
def eval_retrieval(
    config: Annotated[
        str, typer.Option(help=f"Study A config: {', '.join(study_a.CONFIGS)}.")
    ],
    cases: Annotated[
        Path, typer.Option(help="Retrieval cases JSONL file.")
    ] = Path("evals/retrieval_cases.jsonl"),
    repo: Annotated[
        Path, typer.Option(help="Checkout the cases were labeled against.")
    ] = Path("corpora/structlog"),
    out: Annotated[
        Path | None,
        typer.Option(help="Results file [default: results/study_a/<config>.jsonl]."),
    ] = None,
) -> None:
    """Score one retrieval config on the labeled cases and write results JSONL."""
    if not repo.is_dir():
        typer.echo(f"error: repo not found: {repo}", err=True)
        raise typer.Exit(code=2)
    try:
        settings = read_config().settings
        loaded = load_retrieval_cases(cases)
        lines = study_a.run_config(config, loaded, repo, settings)
    except (ConfigError, EvalDataError, EditError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    path = out or study_a.default_out(config, settings)
    study_a.write_results(lines, path)
    typer.echo(study_a.summarize(lines))
    typer.echo(f"wrote {len(lines)} lines to {path}")


@eval_app.command("review")
def eval_review(
    model: Annotated[
        str | None,
        typer.Option(help="Model name from config.yaml [default: every available]."),
    ] = None,
    manifest: Annotated[
        Path, typer.Option(help="Seeded-bug manifest JSONL file.")
    ] = Path("evals/seeded_bugs/manifest.jsonl"),
    repo: Annotated[
        Path, typer.Option(help="Checkout the manifest was labeled against.")
    ] = Path("corpora/structlog"),
    chunker: Annotated[
        str, typer.Option(help=f"Index to use, one of: {', '.join(CHUNKERS)}.")
    ] = "ast",
    runs: Annotated[int, typer.Option(min=1, help="Runs per case.")] = 3,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Results file for every model "
            "[default: results/study_b/<model name>.jsonl, one per model; "
            "results/study_b_no_retrieval/ with --no-retrieval]."
        ),
    ] = None,
    no_retrieval: Annotated[
        bool,
        typer.Option(
            "--no-retrieval",
            help="Review on an empty context: no retrieval, no grading, no index.",
        ),
    ] = False,
) -> None:
    """Review every seeded bug and clean diff, score it, and write results JSONL."""
    # Imported here so other commands start without loading LangGraph.
    from changesrequested.agent.graph import IndexNotFoundError
    from changesrequested.evals import study_b

    if chunker not in CHUNKERS:
        typer.echo(f"error: unknown chunker '{chunker}'", err=True)
        raise typer.Exit(code=1)
    if not repo.is_dir():
        typer.echo(f"error: repo not found: {repo}", err=True)
        raise typer.Exit(code=2)
    try:
        config = read_config()
        entries = _select_models(config, model)
        bugs = load_seeded_bugs(manifest)
    except (ConfigError, EvalDataError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    every: list[dict] = []
    for entry in entries:
        try:
            lines = study_b.run_model(
                entry,
                bugs,
                repo,
                chunker,
                config.settings,
                runs,
                retrieval=not no_retrieval,
            )
        except (EditError, IndexNotFoundError, ValueError) as exc:
            typer.echo(f"error: {entry.name}: {exc}", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(study_b.summarize(lines))
        if out is None:
            path = study_b.default_out(
                entry.name, config.settings, retrieval=not no_retrieval
            )
            study_b.write_results(lines, path)
            typer.echo(f"wrote {len(lines)} lines to {path}")
        every += lines
    if out is not None:
        study_b.write_results(every, out)
        typer.echo(f"wrote {len(every)} lines to {out}")


def _select_models(config: Config, model: str | None) -> list[AnyModel]:
    """The named entry, or every available one (printing each one skipped)."""
    if model is not None:
        return [config.get_model(model)]
    entries = config.available_models()
    for entry in config.models:
        reason = entry.unavailable_reason()
        if reason is not None:
            typer.echo(f"skipped {entry.name}: {reason}")
    if not entries:
        raise ConfigError("no available models")
    return entries


@probe_app.command("memorization")
def probe_memorization(
    samples: Annotated[
        Path,
        typer.Option(help="Sampled functions JSONL: corpus, file and symbol."),
    ],
    out: Annotated[
        Path, typer.Option(dir_okay=False, help="Results JSONL file (replaced).")
    ],
    model: Annotated[
        str | None,
        typer.Option(help="Model name from config.yaml [default: every available]."),
    ] = None,
    corpora: Annotated[
        Path, typer.Option(help="Directory holding each corpus checkout by name.")
    ] = Path("corpora"),
) -> None:
    """Completion probe: score how much of each sampled function a model
    reproduces from its first half."""
    from changesrequested.evals import memorization

    try:
        config = read_config()
        entries = _select_models(config, model)
        loaded = memorization.load_samples(samples)
    except (ConfigError, EvalDataError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    every: list[dict] = []
    for entry in entries:
        try:
            every += memorization.run_probe(entry, loaded, corpora)
        except (memorization.ProbeError, ValueError) as exc:
            typer.echo(f"error: {entry.name}: {exc}", err=True)
            raise typer.Exit(code=1) from None
    memorization.write_results(every, out)
    typer.echo(memorization.summarize(every))
    typer.echo(f"wrote {len(every)} lines to {out}")


@eval_app.command("unlabeled")
def eval_unlabeled(
    results: Annotated[
        Path | None,
        typer.Option(
            help="Study B results file or directory "
            "[default: <results_dir>/study_b in config.yaml]."
        ),
    ] = None,
    labels: Annotated[
        Path, typer.Option(help="Adjudication labels JSONL file.")
    ] = DEFAULT_LABELS,
) -> None:
    """List every unmatched Study B finding that has no adjudication label yet."""
    try:
        path = results or read_config().settings.results_dir / "study_b"
        lines = adjudication.read_results(path)
        findings = adjudication.unmatched_findings(lines)
        loaded = adjudication.load_labels(labels)
        stale = adjudication.check_labels(loaded, findings)
    except (ConfigError, EvalDataError, OSError, ValueError, KeyError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    todo = adjudication.unlabeled(findings, loaded)
    for f in todo:
        typer.echo(
            f"{f.id}  {f.model_name}  {f.case}  {f.file}:{f.line}  "
            f"[{f.severity}] {f.claim}"
        )
    for finding in stale:
        typer.echo(f"warning: label {finding} matches no finding in {path}")
    typer.echo(
        f"{len(todo)} unlabeled of {len(findings)} unmatched findings in {path}"
    )


@app.command()
def report(
    results: Annotated[
        Path | None,
        typer.Option(help="Results directory [default: results_dir in config.yaml]."),
    ] = None,
    readme: Annotated[
        Path, typer.Option(help="README to update between its marker comments.")
    ] = Path("README.md"),
    labels: Annotated[
        Path, typer.Option(help="Adjudication labels for Study B's false alarms.")
    ] = DEFAULT_LABELS,
    check: Annotated[
        bool, typer.Option(help="Write nothing; exit 1 if the README is out of date.")
    ] = False,
) -> None:
    """Render README tables from results/ between marker comments."""
    try:
        results_dir = results or read_config().settings.results_dir
        current = readme.read_bytes().decode("utf-8")
        rendered = render_readme(current, results_dir, labels)
    except (ConfigError, ReportError, OSError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    if check:
        if rendered != current:
            typer.echo(f"{readme} is out of date (run chreq report)", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"{readme} is up to date")
        return
    if rendered != current:
        readme.write_bytes(rendered.encode("utf-8"))
    typer.echo(f"rendered {results_dir} into {readme}")


@config_app.command()
def check() -> None:
    """Validate config.yaml and report which models are usable."""
    try:
        config = read_config()
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    usable = 0
    for entry in config.models:
        if isinstance(entry, CloudModel) and entry.unavailable_reason():
            status = f"missing key ({entry.key_env})"
        elif isinstance(entry, LocalModel) and not endpoint_reachable(entry.endpoint):
            status = f"unreachable ({entry.endpoint})"
        else:
            status = "ok"
            usable += 1
        typer.echo(f"{entry.name}: {status}")

    if usable == 0:
        typer.echo("error: no usable models", err=True)
        raise typer.Exit(code=1)


@data_app.command()
def validate(
    repo: Annotated[Path, typer.Option(help="Checkout the data was labeled against.")],
    cases: Annotated[
        Path | None, typer.Option(help="Retrieval cases JSONL file.")
    ] = None,
    bugs: Annotated[
        Path | None, typer.Option(help="Seeded-bug manifest JSONL file.")
    ] = None,
) -> None:
    """Check retrieval cases or a seeded-bug manifest against a repo checkout."""
    if (cases is None) == (bugs is None):
        typer.echo("error: pass exactly one of --cases or --bugs", err=True)
        raise typer.Exit(code=2)
    if not repo.is_dir():
        typer.echo(f"error: repo not found: {repo}", err=True)
        raise typer.Exit(code=2)

    try:
        if cases is not None:
            path, report = cases, validate_cases_file(cases, repo)
        else:
            assert bugs is not None
            path, report = bugs, validate_bugs_file(bugs, repo)
    except EvalDataError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    for failure in report.failures:
        typer.echo(str(failure))
    if report.failures:
        typer.echo(f"{path}: {len(report.failures)} failures", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"{path}: {report.parsed} records ok")
