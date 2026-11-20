"""`shopsearch` command line. Calls service.py only (commands are added phase by phase).

Exit codes: 0 ok (including zero results), 1 user error, 2 system error.
"""

from __future__ import annotations

import sys
from typing import Annotated

import typer
from rich.console import Console

from shopsearch import __version__
from shopsearch.errors import AppError

app = typer.Typer(
    name="shopsearch",
    help="Hybrid product search: BM25 + dense retrieval, RRF fusion, reranking.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
err_console = Console(stderr=True)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"shopsearch {__version__}")
        raise typer.Exit


@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version", help="Show version and exit.", callback=_print_version, is_eager=True
        ),
    ] = False,
) -> None:
    """ShopSearch CLI."""


def report_error(exc: AppError) -> int:
    err_console.print(f"[bold red]Error[/] [{exc.code}] {exc.message}", highlight=False)
    if exc.hint:
        err_console.print(f"[yellow]Hint:[/] {exc.hint}", highlight=False)
    return exc.exit_code


def main() -> None:
    try:
        app()
    except AppError as exc:
        sys.exit(report_error(exc))
    except Exception as exc:  # last-resort: never dump a traceback on users
        err_console.print(f"[bold red]Unexpected error:[/] {type(exc).__name__}: {exc}")
        sys.exit(2)
