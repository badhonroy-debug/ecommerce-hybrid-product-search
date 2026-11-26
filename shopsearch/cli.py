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
from shopsearch.models import ExpansionMode, RerankProvider, SearchHit, SearchMode, SearchResult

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


@app.command()
def index(
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Rebuild even if the catalog and settings are unchanged."),
    ] = False,
) -> None:
    """Build the BM25 corpus and the dense Qdrant collection (each only if stale)."""
    report = service.build_search_index(_settings(), rebuild=rebuild)
    console.print(f"Index for [bold]{report.products}[/] products -> {report.index_dir}")
    for name, part in (("bm25", report.bm25), ("dense", report.dense)):
        status = "[green]built[/]" if part.built else "up to date"
        console.print(
            f"  {name:<5} {status}: {escape(part.detail)} in {part.seconds:.2f}s "
            f"[dim]({escape(part.reason)})[/]",
            highlight=False,
        )
    if not report.built:
        console.print("Nothing to do. Use --rebuild to force.")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to search for, or an exact SKU.")],
    mode: Annotated[SearchMode, typer.Option("--mode", help="Retrieval mode.")] = (
        SearchMode.HYBRID_RERANK
    ),
    reranker: Annotated[
        RerankProvider | None, typer.Option("--reranker", help="Override RERANK_PROVIDER.")
    ] = None,
    brand: Annotated[str | None, typer.Option("--brand")] = None,
    category: Annotated[str | None, typer.Option("--category")] = None,
    min_price: Annotated[float | None, typer.Option("--min-price")] = None,
    max_price: Annotated[float | None, typer.Option("--max-price")] = None,
    in_stock: Annotated[bool, typer.Option("--in-stock", help="Only in-stock products.")] = False,
    min_rating: Annotated[float | None, typer.Option("--min-rating")] = None,
    top_k: Annotated[int | None, typer.Option("--top-k", help="Results to show.")] = None,
    explain: Annotated[bool, typer.Option("--explain", help="Show per-hit ranks.")] = False,
    expand: Annotated[
        ExpansionMode | None,
        typer.Option(
            "--expand", help="LLM query expansion (hybrid modes; needs ANTHROPIC_API_KEY)."
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the raw SearchResult JSON.")
    ] = False,
) -> None:
    """Search the catalog. Exit 0 even when nothing matches."""
    settings = _settings()
    request = service.build_request(
        query,
        mode=mode,
        reranker=reranker,
        brand=brand,
        category=category,
        min_price=min_price,
        max_price=max_price,
        in_stock=True if in_stock else None,
        min_rating=min_rating,
        top_k=top_k,
        explain=explain,
        expansion=expand,
    )
    with service.open_search_service(settings) as search_service:
        result = search_service.search(request)
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    _print_result(query, result)


def _print_result(query: str, result: SearchResult) -> None:
    for correction in result.corrections:
        console.print(f"[cyan]{escape(correction)}[/]")
    if result.weak_match:
        console.print("[bold yellow]No strong match[/] for this query.", highlight=False)
    for notice in result.notices:
        console.print(f"[yellow]Notice:[/] {escape(notice)}", highlight=False)
    for text in result.expansions:
        console.print(f"[dim]also searched for: {escape(text)}[/]", highlight=False)
    title = f"{escape(query)!s} — {result.mode.value}, {result.match_type.value}"
    if not result.hits:
        console.print(f"No results for {title}.", highlight=False)
        console.print(f"[dim]{result.total_ms:.1f} ms[/]")
        return
    table = Table("#", "sku", "title", "brand", "price", "stock", "score", title=title)
    explain = any(hit.explanation for hit in result.hits)
    fused = result.mode in (SearchMode.HYBRID, SearchMode.HYBRID_RERANK)
    if explain:
        table.add_column("bm25 rank")
        table.add_column("dense rank")
        if fused:
            table.add_column("bm25 contrib")
            table.add_column("dense contrib")
            table.add_column("fused rank")
        if result.reranked:
            table.add_column("rerank score")
            table.add_column("rank change")
    for rank, hit in enumerate(result.hits, start=1):
        row = [
            str(rank),
            hit.sku,
            escape(hit.title),
            hit.brand,
            f"{hit.price:.2f}",
            "yes" if hit.in_stock else "no",
            f"{hit.final_score:.3f}",
        ]
        if explain:
            row.append(str(hit.bm25_rank) if hit.bm25_rank is not None else "-")
            row.append(str(hit.dense_rank) if hit.dense_rank is not None else "-")
            if fused and hit.explanation is not None:
                row.append(f"{hit.explanation.bm25_rrf_contribution:.4f}")
                row.append(f"{hit.explanation.dense_rrf_contribution:.4f}")
                row.append(str(hit.fused_rank))
            if result.reranked and hit.explanation is not None:
                score = hit.explanation.rerank_score
                change = hit.explanation.rank_change
                row.append(f"{score:.3f}" if score is not None else "-")
                row.append(f"{change:+d}" if change is not None else "-")
        table.add_row(*row)
    console.print(table)
    rerank_note = ""
    if result.mode is SearchMode.HYBRID_RERANK:
        rerank_note = (
            f" · reranked by {result.reranker}"
            if result.reranked
            else f" · not reranked ({result.rerank_skipped_reason})"
        )
    console.print(f"[dim]{len(result.hits)} result(s) in {result.total_ms:.1f} ms "
                  f"({_stages(result)}){escape(rerank_note)}[/]")  # fmt: skip


def _stages(result: SearchResult) -> str:
    return ", ".join(
        f"{name} {ms:.1f}" for name, ms in result.stage_latency_ms.model_dump().items() if ms
    )


def _compare_cell(mode: SearchMode, hit: SearchHit) -> str:
    text = f"{escape(hit.title)}\n[dim]{hit.sku} · {hit.final_score:.3f}"
    if mode is SearchMode.HYBRID:
        b = hit.bm25_rank if hit.bm25_rank is not None else "-"
        d = hit.dense_rank if hit.dense_rank is not None else "-"
        text += f" · bm25 #{b} / dense #{d}"
    if mode is SearchMode.HYBRID_RERANK and hit.fused_rank is not None:
        text += f" · fused #{hit.fused_rank}"
    return text + "[/]"


@app.command()
def compare(
    query: Annotated[str, typer.Argument(help="Query to run in every mode.")],
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20, help="Rows per mode.")] = 5,
) -> None:
    """Show bm25, dense, hybrid and hybrid_rerank results side by side (demo command)."""
    with service.open_search_service(_settings()) as search_service:
        columns = search_service.compare(query, top_k=top_k)
    table = Table("#", *(c.mode.value for c in columns), title=escape(query), show_lines=True)
    for rank in range(top_k):
        cells = []
        for column in columns:
            if column.result is None:
                cells.append(f"[dim]{escape(column.unavailable or '')}[/]" if rank == 0 else "")
            elif rank < len(column.result.hits):
                cells.append(_compare_cell(column.mode, column.result.hits[rank]))
            else:
                cells.append("[dim]-[/]" if rank or column.result.hits else "[dim]no results[/]")
        table.add_row(str(rank + 1), *cells)
    console.print(table)
    for column in columns:
        if column.result is None:
            continue
        notes = [*column.result.corrections, *column.result.notices]
        note = f" · {escape('; '.join(notes))}" if notes else ""
        console.print(
            f"[dim]{column.mode.value}: {column.result.total_ms:.1f} ms "
            f"({_stages(column.result)}){note}[/]",
            highlight=False,
        )


@app.command()
def stats() -> None:
    """Catalog counts, index manifest and model names (SPEC §13)."""
    settings = _settings()
    with service.open_search_service(settings) as search_service:
        data = search_service.stats()
    manifest = service.index_manifest(settings) or {}
    console.print(
        f"[bold]{data['products']}[/] products ({data['in_stock']} in stock), "
        f"{len(data['brands'])} brands, {len(data['categories'])} categories, "
        f"{len(data['subcategories'])} subcategories; price {data['price_range'][0]:.2f}"
        f" to {data['price_range'][1]:.2f}",
        highlight=False,
    )
    console.print(f"Brands: {', '.join(data['brands'])}", highlight=False)
    console.print(f"Categories: {', '.join(data['categories'])}", highlight=False)
    models = data["models"]
    console.print(
        f"Models: embedding {models['embedding']}, local reranker {models['local_reranker']}, "
        f"Cohere {models['cohere_reranker']} (rerankers available: "
        f"{', '.join(data['rerankers_available'])})",
        highlight=False,
    )
    console.print(f"Config: {data['config']}", highlight=False)
    info = manifest.get("info", {})
    console.print(
        f"Index: catalog sha256 {str(manifest.get('catalog_sha256', '?'))[:12]}…, "
        f"built {info.get('built_at', '?')}, bm25 {manifest.get('bm25')}, "
        f"dense {manifest.get('dense')}",
        highlight=False,
    )


@app.command("eval")
def evaluate(
    split: Annotated[
        str, typer.Option("--split", help="dev (tuning) or test (final, once).")
    ] = "dev",
    compare: Annotated[
        bool, typer.Option("--compare", help="dev: run ablations and choose the final config.")
    ] = False,
    reranker: Annotated[
        RerankProvider | None,
        typer.Option("--reranker", help="Only this reranker (default: local + cohere if keyed)."),
    ] = None,
    cohere_rpm: Annotated[
        float, typer.Option("--cohere-rpm", min=0, help="Cohere calls per minute (trial limits).")
    ] = 9.0,
    report: Annotated[
        bool, typer.Option("--report", help="Only re-render docs/EVALUATION.md from saved results.")
    ] = False,
    config: Annotated[
        str,
        typer.Option(
            "--config", help="test only: final (dev-chosen) or shipped (defaults, post-hoc)."
        ),
    ] = "final",
    expansion: Annotated[
        bool, typer.Option("--expansion", help="dev only: LLM query expansion study.")
    ] = False,
    probes: Annotated[
        bool, typer.Option("--probes", help="Run the probe set (data/probe_queries.yaml).")
    ] = False,
) -> None:
    """Evaluate on the golden set (SPEC §14). Tuning happens on dev only."""
    if report:
        console.print(f"Wrote {service.write_eval_report()}")
        return
    if split not in ("dev", "test"):
        raise typer.BadParameter("--split must be dev or test")
    if config not in ("final", "shipped"):
        raise typer.BadParameter("--config must be final or shipped")
    if split == "test" and compare:
        console.print("[yellow]Note:[/] ablations run on dev only; test runs the final config.")
    rerankers = None if reranker is None else [reranker]
    summary = service.run_evaluation(
        _settings(), split=split, compare=compare, rerankers=rerankers, cohere_rpm=cohere_rpm,
        progress=lambda msg: err_console.print(f"[dim]{escape(msg)}[/]"),
        config=config, expansion_study=expansion, probes=probes,
    )  # fmt: skip
    if summary.kind == "probes":
        _print_probes(summary)
        return
    suffix = {"shipped": " · shipped defaults (post-hoc)", "expansion": " · query expansion study"}
    title = f"{split} split" + suffix.get(summary.kind, "")
    table = Table("run", "ndcg@10", "hit@1", "mrr@10", "recall@50", "not reranked", "cohere calls",
                  "s", title=title)  # fmt: skip
    for run in summary.runs:
        o = run["overall"]
        fallbacks = "-" if run["not_reranked"] is None else str(run["not_reranked"])
        table.add_row(
            escape(run["name"]),
            f"{o['ndcg@10']:.3f}",
            f"{o['hit@1']:.3f}",
            f"{o['mrr@10']:.3f}",
            f"{o['recall@50']:.3f}",
            fallbacks,
            str(run["cohere_api_calls"]),
            f"{run['seconds']:.0f}",
        )
    console.print(table)
    for decision in summary.decisions:
        console.print(
            f"  {decision['knob']}: chose {decision['chosen']!r} ({escape(decision['reason'])})",
            highlight=False,
        )
    if summary.final_config is not None:
        final = summary.final_config
        console.print(
            f"Final overrides: {final['overrides'] or 'defaults'}; "
            f"thresholds: {final['thresholds']}",
            highlight=False,
        )
    if summary.expansion_decision is not None:
        d = summary.expansion_decision
        console.print(f"Query expansion: chose {d['chosen']!r} ({escape(d['reason'])})",
                      highlight=False)  # fmt: skip
    console.print(f"Cohere API calls: {summary.cohere_api_calls}; "
                  f"query expansion API calls: {summary.expansion_api_calls}")  # fmt: skip
    for path in summary.written:
        console.print(f"Wrote {path}")
    if summary.written:
        console.print(f"Wrote {service.write_eval_report()}")


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _print_probes(summary: service.EvalSummary) -> None:
    table = Table("run", "zero weak", "zero clear", "zero hard", "answerable weak",
                  "negation ndcg", "price ndcg", "price ok@5", title="probe set")  # fmt: skip
    for run in summary.runs:
        table.add_row(
            escape(run["name"]), _rate(run["zero_weak_rate"]), _rate(run["zero_clear_weak_rate"]),
            _rate(run["zero_hard_weak_rate"]), _rate(run["answerable_weak_rate"]),
            _rate(run["negation_ndcg@10"]), _rate(run["price_ndcg@10"]),
            _rate(run["price_satisfaction@5"]),
        )  # fmt: skip
    console.print(table)
    console.print(f"Cohere API calls: {summary.cohere_api_calls}; "
                  f"query expansion API calls: {summary.expansion_api_calls}")  # fmt: skip
    for path in summary.written:
        console.print(f"Wrote {path}")
    console.print(f"Wrote {service.write_eval_report()}")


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


@golden_app.command("probes")
def golden_probes() -> None:
    """Validate the probe set (data/probe_queries.yaml). Exits 1 if there are errors."""
    report = service.check_probe_set(_settings())
    kinds: dict[str, int] = {}
    for probe in report.probes:
        kinds[probe.kind] = kinds.get(probe.kind, 0) + 1
    console.print(f"{len(report.probes)} probes: {kinds}", highlight=False)
    for probe_id, counts in report.label_counts.items():
        console.print(f"  {probe_id}: grade2={counts[2]} grade1={counts[1]}", highlight=False)
    for error in report.errors:
        console.print(f"[bold red]ERROR[/]: {escape(error)}", highlight=False)
    console.print(f"{len(report.errors)} error(s)")
    if not report.ok:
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
