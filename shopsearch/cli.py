"""`shopsearch` command line. Calls service.py only (commands are added phase by phase).

Exit codes: 0 ok (including zero results), 1 user error, 2 system error.
"""

from __future__ import annotations

import sys
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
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


golden_app = typer.Typer(help="Golden query set tools.", no_args_is_help=True)
app.add_typer(golden_app, name="golden")

_LEVEL_STYLE = {"error": "bold red", "warning": "yellow", "info": "cyan"}


@golden_app.command("check")
def golden_check(
    issues_only: Annotated[
        bool, typer.Option("--issues-only", help="Only print queries that have issues.")
    ] = False,
) -> None:
    """Validate golden queries against the catalog. Exits 1 if there are errors."""
    report = service.check_golden_set(_settings())
    console.print(f"Catalog: {report.catalog_size} products; queries: {len(report.queries)}")
    for q in report.queries:
        q_issues = report.issues_for(q.query_id)
        if issues_only and not q_issues:
            continue
        filters = q.filters.model_dump(exclude_none=True) if q.filters else None
        meta = escape(f"[{q.query_type.value} | {q.split} | {q.source}]")
        console.print(
            f"\n[bold]{q.query_id}[/] {meta} {escape(repr(q.query))}"
            + (f"  filters={escape(str(filters))}" if filters else ""),
            highlight=False,
        )
        for rule in q.rules:
            console.print(f"    g{rule.grade} {rule.where} -> {rule.matches}", highlight=False)
        console.print(f"    labels: grade2={q.grade2} grade1={q.grade1}", highlight=False)
        for t in q.terms:
            target = f", target docs={t.target_docs}/{t.targets}" if t.targets else ""
            console.print(
                f"    term {t.term!r}: catalog docs={t.catalog_docs}{target}", highlight=False
            )
        for v in q.variants:
            console.print(
                f"    spelling {v.british!r}->{v.american!r}: british docs={v.british_docs}, "
                f"american docs={v.american_docs}, american on grade-2 targets="
                f"{v.american_targets}/{v.targets}",
                highlight=False,
            )
        if q.query_type.value.startswith("zero_result"):
            console.print(
                f"    matching subcategories: {q.matched_subcategories or 'none'}", highlight=False
            )
        for issue in q_issues:
            console.print(
                f"    [{_LEVEL_STYLE[issue.level]}]{issue.level.upper()}[/]: {issue.message}",
                highlight=False,
            )

    table = Table("query_type", "dev", "test", "total", title="Queries per type per split")
    for query_type, counts in report.counts.items():
        flag = " [yellow](< 4 test)[/]" if counts["test"] < 4 else ""
        table.add_row(
            query_type + flag, str(counts["dev"]), str(counts["test"]), str(sum(counts.values()))
        )
    dev = sum(c["dev"] for c in report.counts.values())
    test = sum(c["test"] for c in report.counts.values())
    table.add_row("[bold]all", str(dev), str(test), str(dev + test))
    console.print()
    console.print(table)
    for issue in (i for i in report.issues if i.query_id is None):
        console.print(
            f"[{_LEVEL_STYLE[issue.level]}]{issue.level.upper()}[/]: {issue.message}",
            highlight=False,
        )
    console.print(
        f"\n{report.count('error')} error(s), {report.count('warning')} warning(s), "
        f"{report.count('info')} info"
    )
    if report.has_errors:
        raise typer.Exit(1)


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
