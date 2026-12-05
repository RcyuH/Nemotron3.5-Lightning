from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .config import load_config
from .metadata import audit_metadata
from .metadata.index import build_index
from .orchestration import PipelineRunner
from .reporting import corpus_report
from .storage import validate_output_tree
from .utils import atomic_write_json


app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
console = Console()
ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", exists=True, dir_okay=False)
]


def _print(value: object) -> None:
    console.print_json(json.dumps(value, ensure_ascii=False, default=str))


@app.command()
def audit(config: ConfigOption) -> None:
    """Inspect actual metadata schemas and corpus counts without cloning repositories."""
    settings = load_config(config)
    report = audit_metadata(settings.sources.metadata_paths, settings.sources.revisions)
    output = settings.paths.reports / "metadata-audit.json"
    atomic_write_json(output, report)
    _print({**report, "report": str(output)})


@app.command("plan")
def plan_command(config: ConfigOption) -> None:
    """Build the disk-backed normalized task index used by run."""
    settings = load_config(config)
    database = settings.paths.state / "metadata.sqlite3"
    report = build_index(
        settings.sources.metadata_paths,
        settings.sources.revisions,
        database,
    )
    _print(report)


@app.command()
def run(
    config: ConfigOption,
    force: Annotated[
        bool,
        typer.Option("--force", help="Rebuild repositories already marked cleaned."),
    ] = False,
    repository: Annotated[
        str | None,
        typer.Option(
            "--repository",
            help="Process one canonical owner/repository for a smoke run.",
        ),
    ] = None,
    max_tasks: Annotated[
        int | None,
        typer.Option(
            "--max-tasks",
            min=1,
            help="Temporarily cap tasks for each selected repository.",
        ),
    ] = None,
) -> None:
    """Clone one repository at a time, build documents, publish, then clean the clone."""
    settings = load_config(config)
    database = settings.paths.state / "metadata.sqlite3"
    if not database.is_file():
        raise typer.BadParameter(
            "Metadata index is missing; run `midtraining-data plan` first"
        )
    if max_tasks is not None:
        settings.limits.max_tasks_per_repo = max_tasks
    report = PipelineRunner(settings, database).run(force=force, repository=repository)
    _print(report)


@app.command()
def validate(config: ConfigOption) -> None:
    """Validate final id/text files against provenance, checksums and byte loss spans."""
    settings = load_config(config)
    report = validate_output_tree(settings.paths.final_data, settings.paths.auxiliary)
    output = settings.paths.reports / "validation.json"
    atomic_write_json(output, report)
    _print({**report, "report": str(output)})
    if not report["valid"]:
        raise typer.Exit(1)


@app.command()
def report(config: ConfigOption) -> None:
    """Aggregate record, word, byte and loss-bearing volume statistics."""
    settings = load_config(config)
    value = corpus_report(settings.paths.final_data, settings.paths.auxiliary)
    output = settings.paths.reports / "corpus-report.json"
    atomic_write_json(output, value)
    _print({**value, "report": str(output)})


@app.command("show-config")
def show_config(config: ConfigOption) -> None:
    """Resolve and display the validated configuration."""
    _print(load_config(config).model_dump(mode="json"))


@app.command("judge-existing")
def judge_existing(
    config: ConfigOption,
    output: Annotated[
        Path,
        typer.Option(
            "--output", help="Separate directory for judge cache and exports."
        ),
    ],
    judge_config: Annotated[
        Path | None, typer.Option("--judge-config", exists=True, dir_okay=False)
    ] = None,
    judge_url: Annotated[
        str | None,
        typer.Option("--judge-url", help="vLLM server URL; no API key required."),
    ] = None,
    model_name: Annotated[
        str | None,
        typer.Option("--model-name", "--model_name", help="Model name served by vLLM."),
    ] = None,
    max_input_characters: Annotated[
        int | None, typer.Option("--max-input-characters", min=1000)
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Count inputs without API calls or output writes."
        ),
    ] = False,
) -> None:
    """Judge existing Issue–PR text, cache verdicts, and export clean samples with sidecars."""
    import yaml

    from .config import LLMConfig
    from .postjudge import run_postjudge, vllm_config

    try:
        if judge_config is not None:
            if judge_url is not None or model_name is not None:
                raise ValueError(
                    "Use either --judge-config or --judge-url with --model-name"
                )
            llm = LLMConfig.model_validate(
                yaml.safe_load(judge_config.read_text(encoding="utf-8"))
            )
        else:
            if judge_url is None or model_name is None:
                raise ValueError(
                    "Provide both --judge-url and --model-name, or --judge-config"
                )
            llm = vllm_config(judge_url, model_name)
        if max_input_characters is not None:
            llm.max_input_characters = max_input_characters
        result = run_postjudge(
            load_config(config), llm, output, limit=limit, dry_run=dry_run
        )
    except (ValueError, BlockingIOError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _print(result)
    if result.get("status") == "completed_with_errors":
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
