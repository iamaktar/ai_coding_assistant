"""Typer + Rich command-line interface for the AI Coding Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax

from ai_coding_assistant.config import Settings, configure_logging
from ai_coding_assistant.core.assistant import CodingAssistant
from ai_coding_assistant.core.file_ops import SandboxSecurityError
from ai_coding_assistant.llm.client import GeminiLLMClient

app = typer.Typer(
    name="ai-assistant",
    help="Code-aware AI Coding Assistant powered by RAG and Gemini.",
    no_args_is_help=True,
)
console = Console()


def _build_assistant(workspace: Path | None = None) -> CodingAssistant:
    """Instantiate Settings, GeminiLLMClient, and CodingAssistant."""
    settings = Settings()
    if workspace is not None:
        settings.workspace_root = workspace.expanduser().resolve()
    configure_logging(settings.log_level)

    try:
        api_key = settings.require_api_key()
    except ValueError as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    llm_client = GeminiLLMClient(
        api_key=api_key,
        model_name=settings.gemini_model,
        embedding_model=settings.embedding_model,
        max_retries=settings.max_retries,
    )
    return CodingAssistant(settings=settings, llm_client=llm_client)


def _render_stream(chunks_iter: object, title: str) -> str:
    """Stream Markdown output live inside a Rich panel."""
    collected: list[str] = []
    with Live(
        Panel("Thinking...", title=title, border_style="cyan"),
        console=console,
        refresh_per_second=10,
    ) as live:
        for token in chunks_iter:  # type: ignore[union-attr]
            collected.append(token)
            live.update(Panel(Markdown("".join(collected)), title=title, border_style="cyan"))
    return "".join(collected)


def _print_usage(assistant: CodingAssistant) -> None:
    """Display cumulative token consumption for the command."""
    usage = assistant.llm_client.usage
    console.print(
        f"[dim]Tokens used — prompt: {usage.prompt_tokens}, "
        f"completion: {usage.completion_tokens}, total: {usage.total_tokens}[/dim]"
    )


@app.command()
def index(
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
    clear: Annotated[
        bool, typer.Option("--clear", help="Clear existing index before rebuilding.")
    ] = False,
) -> None:
    """Scan and index a local repository into ChromaDB."""
    assistant = _build_assistant(workspace)
    with console.status(
        f"[bold cyan]Indexing {assistant.settings.workspace_root}...[/bold cyan]"
    ):
        count = assistant.index_repository(clear_existing=clear)

    if count == 0:
        console.print("[yellow]No supported source files were found to index.[/yellow]")
    else:
        console.print(
            f"[bold green]Indexed {count} code chunks[/bold green] from "
            f"`{assistant.settings.workspace_root}`."
        )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question about the indexed codebase.")],
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
) -> None:
    """Ask an architectural or implementation question with file:line citations."""
    assistant = _build_assistant(workspace)
    _render_stream(assistant.stream_ask(question), title="Explain / Q&A")
    _print_usage(assistant)


@app.command()
def generate(
    instruction: Annotated[
        str, typer.Argument(help="Describe the function, module, or tests to generate.")
    ],
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
) -> None:
    """Generate new code matching existing repository conventions."""
    assistant = _build_assistant(workspace)
    _render_stream(assistant.stream_generate(instruction), title="Code Generation")
    _print_usage(assistant)


@app.command()
def debug(
    error_trace: Annotated[
        str | None,
        typer.Argument(help="Error message or stack trace text (or use --trace-file)."),
    ] = None,
    trace_file: Annotated[
        Path | None,
        typer.Option("--trace-file", "-f", help="Path to a text file containing a stack trace."),
    ] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
) -> None:
    """Diagnose a stack trace or error message and propose a targeted fix."""
    assistant = _build_assistant(workspace)
    trace_text = error_trace or ""
    if trace_file is not None:
        trace_text = trace_file.read_text(encoding="utf-8", errors="replace")

    if not trace_text.strip():
        console.print("[red]Provide an error trace argument or --trace-file.[/red]")
        raise typer.Exit(code=1)

    _render_stream(assistant.stream_debug(trace_text), title="Root-Cause Debug")
    _print_usage(assistant)


@app.command()
def refactor(
    target_file: Annotated[
        str, typer.Argument(help="Relative path to the file to refactor.")
    ],
    instruction: Annotated[
        str, typer.Argument(help="Refactoring goal or improvement instructions.")
    ],
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
) -> None:
    """Propose a refactor as a unified diff and apply only after explicit approval."""
    assistant = _build_assistant(workspace)
    try:
        with console.status(f"[bold cyan]Generating refactor for {target_file}...[/bold cyan]"):
            result = assistant.propose_refactor(target_file, instruction)
    except (FileNotFoundError, SandboxSecurityError) as exc:
        console.print(f"[bold red]File Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(Panel(Markdown(result.explanation), title="Refactor Summary", border_style="green"))

    if not result.diff.has_changes:
        console.print("[yellow]No changes were proposed for this file.[/yellow]")
        _print_usage(assistant)
        return

    console.print(
        Panel(
            Syntax(result.diff.unified_diff, "diff", theme="monokai", line_numbers=False),
            title=f"Unified Diff — {result.rel_path}",
            border_style="yellow",
        )
    )
    _print_usage(assistant)

    if Confirm.ask(f"Apply these changes to `{result.rel_path}`?", default=False):
        written_path = assistant.apply_refactor(result, approved=True)
        console.print(f"[bold green]Updated file:[/bold green] {written_path}")
    else:
        console.print("[dim]Aborted. No files were modified.[/dim]")


@app.command()
def chat(
    workspace: Annotated[
        Path | None, typer.Option("--workspace", "-w", help="Path to repository root.")
    ] = None,
) -> None:
    """Launch an interactive coding assistant REPL session."""
    assistant = _build_assistant(workspace)
    console.print(
        Panel(
            "Commands: type any question directly, or prefix with `/generate`, `/debug`, "
            "`/index`, or `/exit`.",
            title=f"AI Coding Assistant — {assistant.settings.workspace_root.name}",
            border_style="blue",
        )
    )

    while True:
        user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]").strip()
        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
            _print_usage(assistant)
            break
        if user_input.lower() == "/index":
            with console.status("[cyan]Re-indexing repository...[/cyan]"):
                count = assistant.index_repository(clear_existing=True)
            console.print(f"[green]Indexed {count} chunks.[/green]")
            continue
        if user_input.startswith("/generate "):
            _render_stream(
                assistant.stream_generate(user_input.removeprefix("/generate ").strip()),
                title="Code Generation",
            )
            continue
        if user_input.startswith("/debug "):
            _render_stream(
                assistant.stream_debug(user_input.removeprefix("/debug ").strip()),
                title="Root-Cause Debug",
            )
            continue

        _render_stream(assistant.stream_ask(user_input), title="Assistant")


if __name__ == "__main__":
    app()