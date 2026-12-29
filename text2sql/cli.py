"""CLI interface for text2sql."""

from __future__ import annotations

import os
import sys
from importlib.resources import files
from pathlib import Path

import click
from rich.console import Console
from rich.cells import cell_len
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table as RichTable
from rich.text import Text

from text2sql.core import TextSQL

console = Console()


def _configure_openai_compatible_provider(model: str) -> None:
    """Bridge SiliconFlow settings to the OpenAI-compatible SDK."""
    normalized = model.lower()
    if "qwen" not in normalized and "siliconflow" not in normalized:
        return

    if not os.environ.get("OPENAI_API_KEY") and os.environ.get("SILICONFLOW_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["SILICONFLOW_API_KEY"]
    if not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = os.environ.get(
            "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
        )


@click.group()
@click.version_option(package_name="text2sql")
def main():
    """text2sql - Ask your database questions in plain English."""
    pass


@main.command("install-improvement-skill")
@click.argument("target", type=click.Path(file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Replace an existing skill file")
def install_improvement_skill(target, force):
    """Install the host-agnostic improvement skill under TARGET."""
    destination = target / "improve-text2sql" / "SKILL.md"
    if destination.exists() and not force:
        raise click.ClickException(f"{destination} already exists; use --force to replace it")
    content = (
        files("text2sql")
        .joinpath("skills", "improve-text2sql", "SKILL.md")
        .read_text(encoding="utf-8")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    console.print(f"[green]Installed:[/green] {destination}")


@main.command()
@click.argument("connection_string")
@click.option("--model", default="anthropic:claude-sonnet-4-6", help="Model (e.g. anthropic:claude-sonnet-4-6, openai:gpt-4o, ollama:llama3)")
@click.option("--metadata-hint", default=None, help="Tell the LLM where custom metadata lives")
@click.option("--step-log-file", default=None, help="Write every pipeline step to JSONL")
def ask(connection_string, model, metadata_hint, step_log_file):
    """Interactive question mode."""
    _configure_openai_compatible_provider(model)
    try:
        engine = TextSQL(
            connection_string,
            model=model,
            metadata_hint=metadata_hint,
            step_log_file=step_log_file,
            print_steps=False,
        )
    except Exception as e:
        console.print(f"[red]Failed to connect: {e}[/red]")
        sys.exit(1)

    console.print(Panel.fit(
        f"Connected to {engine.db.dialect} database",
        title="text2sql", border_style="green",
    ))
    session_id = None

    while True:
        try:
            question = console.input("[bold cyan]Q:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        try:
            result = engine.chat(question, session_id=session_id)
        except KeyboardInterrupt:
            console.print()
            break
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/red]")
            continue
        session_id = result.session_id

        if result.sql:
            console.print()
            console.print(Syntax(
                result.sql, "sql", theme="monokai", line_numbers=False,
                word_wrap=True,
            ))

        if result.error:
            console.print(f"\n[red]Error: {result.error}[/red]")
        else:
            if getattr(result, "commentary", ""):
                console.print(Text(result.commentary, style="dim"))
            _print_table(result.data)
        console.print()


@main.command()
@click.argument("connection_string")
@click.argument("question")
@click.option("--model", default="anthropic:claude-sonnet-4-6")
@click.option("--metadata-hint", default=None)
@click.option("--json-output", is_flag=True, help="Output JSON")
@click.option("--step-log-file", default=None, help="Write every pipeline step to JSONL")
def query(connection_string, question, model, metadata_hint, json_output, step_log_file):
    """Ask a single question (non-interactive)."""
    import json as json_mod

    _configure_openai_compatible_provider(model)
    engine = TextSQL(
        connection_string,
        model=model,
        metadata_hint=metadata_hint,
        step_log_file=step_log_file,
        print_steps=False,
    )
    try:
        result = engine.ask(question)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    if json_output:
        click.echo(json_mod.dumps({
            "question": result.question,
            "sql": result.sql,
            "data": result.data,
            "error": result.error,
            "commentary": getattr(result, "commentary", ""),
            "tool_calls": result.tool_calls_made,
        }, indent=2, default=str))
    else:
        if result.sql:
            click.echo(result.sql)
        if result.error:
            click.echo(f"Error: {result.error}", err=True)
            sys.exit(1)
        else:
            if getattr(result, "commentary", ""):
                click.echo(result.commentary)
            _print_table(result.data)


def _print_table(data, max_rows=50):
    """Pretty-print query results."""
    if not data:
        console.print("[dim]未找到匹配结果（0 行）[/dim]")
        return

    if len(data) > max_rows:
        console.print(f"[dim]Showing {max_rows} of {len(data)} rows[/dim]")
    columns = list(data[0])
    rows = data[:max_rows]
    # Allow enough room for headers and useful cell content. Fall back to
    # per-record fields instead of squeezing many columns into unreadable cells.
    minimum_width = 1 + sum(
        3 + max(8, min(24, cell_len(str(column)))) for column in columns
    )
    if minimum_width > console.width:
        for index, row in enumerate(rows, 1):
            table = RichTable(title=f"第 {index} 条", show_header=False)
            table.add_column(overflow="fold", ratio=1)
            table.add_column(overflow="fold", ratio=3)
            for column in columns:
                value = row.get(column)
                table.add_row(Text(str(column)), Text("—" if value is None else str(value)))
            console.print(table)
        return

    table = RichTable(show_lines=False, row_styles=["", "dim"])
    for column in columns:
        table.add_column(str(column), overflow="fold")
    for row in rows:
        table.add_row(*[
            Text("—" if row.get(column) is None else str(row[column]))
            for column in columns
        ])
    console.print(table)
