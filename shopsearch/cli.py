"""`shopsearch` command line. Calls service.py only (commands are added phase by phase).

Exit codes: 0 ok (including zero results), 1 user error, 2 system error.
"""

from __future__ import annotations

import sys
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from shopsearch import __version__, service
from shopsearch.config import Settings, load_settings
from shopsearch.errors import AppError
from shopsearch.log import configure_logging

app = typer.Typer(
    name="shopsearch",
    help="Hybrid product search: BM25 + dense retrieval, RRF fusion, reranking.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console()
err_console = Console(stderr=True)


def _settings() -> Settings:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_format)
    return settings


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


@app.command()
def generate(
    size: Annotated[
        int | None, typer.Option("--size", min=1, help="Number of products (default CATALOG_SIZE).")
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Seed (default CATALOG_SEED).")] = None,
) -> None:
    """Generate the synthetic catalog and golden queries (deterministic for size + seed)."""
    report = service.generate_data(_settings(), size=size, seed=seed)

    console.print(
        f"Wrote [bold]{report.size}[/] products ({report.brands} brands) -> {report.catalog_path}"
    )
    console.print(f"  sha256 {report.catalog_sha256}", style="dim")
    categories = Table("category", "products", title=f"Catalog (seed {report.seed})")
    for category, count in report.products_by_category.items():
        categories.add_row(category, str(count))
    console.print(categories)

    queries = Table("query_type", "dev", "test", "total", title="Golden queries")
    total = {"dev": 0, "test": 0}
    for query_type, counts in report.queries_by_type.items():
        queries.add_row(
            query_type, str(counts["dev"]), str(counts["test"]), str(sum(counts.values()))
        )
        total["dev"] += counts["dev"]
        total["test"] += counts["test"]
    queries.add_row("[bold]all", str(total["dev"]), str(total["test"]), str(sum(total.values())))
    console.print(queries)
    console.print(f"Wrote golden queries -> {report.golden_path}")
    console.print(f"  sha256 {report.golden_sha256}", style="dim")
    if report.skipped_queries:
        console.print(
            f"[yellow]Notice:[/] {len(report.skipped_queries)} queries matched no product in this "
            f"catalog and were skipped: {', '.join(report.skipped_queries)}",
            highlight=False,
        )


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
