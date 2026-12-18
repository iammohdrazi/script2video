"""Typer CLI entry point for script2video."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from script2video.pipeline import run_pipeline
from script2video.preflight import PreflightError, run_preflight
from script2video.script_parser import ScriptParseError, parse_script_file
from script2video.settings import load_settings
from script2video.utils.logging import configure_logging, get_console

app = typer.Typer(
    name="script2video",
    help="Turn a text script into a finished MP4 with AI video clips and voiceover.",
    no_args_is_help=True,
)


@app.command("run")
def run_command(
    script: Annotated[
        Path,
        typer.Argument(help="Path to the structured script file (e.g. data/scripts/sample.md)."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory for audio, clips, and final video."),
    ] = Path("data/outputs"),
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Run preflight checks and print the execution plan without loading any model.",
        ),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="Logging level (DEBUG, INFO, WARNING, ERROR)."),
    ] = "INFO",
) -> None:
    """Parse a script, generate narration + video clips, and export the final MP4."""
    settings = load_settings()
    log_file = None if dry_run else out / settings.paths.logs_subdir / "script2video.log"
    configure_logging(level=log_level, log_file=log_file)
    console = get_console()

    try:
        final_path = run_pipeline(
            script_path=script,
            out_dir=out,
            settings=settings,
            dry_run=dry_run,
        )
        if final_path is not None:
            console.print(f"\n[bold green]SUCCESS:[/bold green] {final_path}")
    except (PreflightError, ScriptParseError, FileNotFoundError, ValueError) as exc:
        console.print(f"\n[bold red]ERROR:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt as exc:
        console.print("\n[yellow]Interrupted by user. Completed scenes are saved and resumable.[/yellow]")
        raise typer.Exit(code=130) from exc
    except Exception as exc:
        console.print(f"\n[bold red]FAILED:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("check")
def check_command(
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory to check disk space against."),
    ] = Path("data/outputs"),
) -> None:
    """Run preflight hardware, tool, and supply-chain safety checks."""
    settings = load_settings()
    report = run_preflight(settings=settings, output_dir=out)
    console = get_console()

    table = Table(title="script2video Preflight Report")
    table.add_column("Check", style="bold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Detail")

    for check in report.checks:
        if check.passed:
            status = "[green]PASS[/green]"
        elif check.critical:
            status = "[red]FAIL[/red]"
        else:
            status = "[yellow]WARN[/yellow]"
        table.add_row(check.name, status, check.detail)

    console.print(table)
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("parse")
def parse_command(
    script: Annotated[Path, typer.Argument(help="Path to the script file to inspect.")],
) -> None:
    """Parse and display scenes from a script file without running generation."""
    console = get_console()
    try:
        scenes = parse_script_file(script)
    except (ScriptParseError, FileNotFoundError) as exc:
        console.print(f"[bold red]ERROR:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Parsed Scenes: {script.name}", show_lines=True)
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Duration", justify="right")
    table.add_column("Narration")
    table.add_column("Visual Prompt")
    for scene in scenes:
        dur = f"{scene.duration_seconds:.1f}s" if scene.duration_seconds else "default"
        table.add_row(str(scene.index), scene.title, dur, scene.narration, scene.visual_prompt)
    console.print(table)


if __name__ == "__main__":
    app()
