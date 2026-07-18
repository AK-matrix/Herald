"""Command-line entry point for ingestion and benchmarking.

Exposes two subcommands used by the Makefile:

* ``herald ingest --ticker AAPL --years "2021 2022 2023"``
* ``herald benchmark --tiers all``
"""

from __future__ import annotations

import argparse
import asyncio
import re

from herald.config import Settings, get_settings
from herald.evaluation.benchmark import BenchmarkRunner, load_questions, summarize
from herald.graph import build_graph
from herald.ingestion.chunker import Chunker
from herald.ingestion.edgar_client import EdgarClient
from herald.ingestion.pipeline import IngestionPipeline
from herald.ingestion.section_parser import SectionParser
from herald.logging import configure_logging, get_logger
from herald.storage import InMemoryChunkRepository

logger = get_logger(__name__)


def _parse_years(raw: str) -> list[int]:
    """Parse a space- or comma-separated list of years."""
    return [int(token) for token in re.split(r"[ ,]+", raw.strip()) if token]


def _parse_tiers(raw: str) -> list[int]:
    """Parse the ``--tiers`` argument (``all`` or a list)."""
    if raw.strip().lower() == "all":
        return [1, 2, 3]
    return [int(token) for token in re.split(r"[ ,]+", raw.strip()) if token]


async def _ingest(settings: Settings, ticker: str, years: list[int]) -> int:
    """Ingest a company's filings and print a per-filing report."""
    async with EdgarClient(settings) as edgar:
        pipeline = IngestionPipeline(
            edgar, SectionParser(), Chunker(), InMemoryChunkRepository(), settings
        )
        results = await pipeline.ingest_company(ticker, years)
    for result in results:
        logger.info(
            "cli.ingested",
            ticker=result.ticker,
            fiscal_year=result.fiscal_year,
            status=result.status,
            chunks=result.chunk_count,
        )
    return 0 if all(r.status == "ingested" for r in results) else 1


async def _benchmark(settings: Settings, tiers: list[int]) -> int:
    """Run the benchmark for the given tiers and print per-tier summaries."""
    runner = BenchmarkRunner(build_graph(settings))
    questions = [q for tier in tiers for q in load_questions(tier)]
    summary = summarize(await runner.run(questions))
    for tier, stats in summary.items():
        logger.info("cli.benchmark_tier", tier=tier, **stats)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="herald")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a company's 10-Ks")
    ingest_parser.add_argument("--ticker", required=True)
    ingest_parser.add_argument("--years", required=True, help='e.g. "2021 2022 2023"')

    benchmark_parser = subparsers.add_parser("benchmark", help="Run the benchmark")
    benchmark_parser.add_argument("--tiers", default="all")

    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings)

    if args.command == "ingest":
        return asyncio.run(_ingest(settings, args.ticker, _parse_years(args.years)))
    return asyncio.run(_benchmark(settings, _parse_tiers(args.tiers)))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
