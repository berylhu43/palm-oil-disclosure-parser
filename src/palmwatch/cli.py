"""CLI for the palmwatch project."""

import json
import logging
from pathlib import Path
from typing import Any

import click

from palmwatch.evaluation import discover_evaluators
from palmwatch.parser import discover_parsers
from palmwatch.pipeline import (
    DEFAULT_EXPECTED_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PDF_DIR,
    run_evaluation,
    run_parsing,
    run_pipeline,
)

logger = logging.getLogger(__name__)

PARSERS = discover_parsers()
EVALUATORS = discover_evaluators()


def _parse_params(params: tuple[str, ...]) -> dict[str, Any]:
    """Convert a tuple of 'key=value' strings into a dict.

    Values are automatically coerced via ``json.loads`` so that numbers,
    booleans, and lists come through with the right types.  Plain strings
    are kept as-is.
    """
    parsed: dict[str, Any] = {}
    for p in params:
        key, _, value = p.partition("=")
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            pass
        parsed[key] = value
    return parsed


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """Palmwatch CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--parser",
    "parser_name",
    required=True,
    type=click.Choice(PARSERS.keys(), case_sensitive=True),
    help="Name of the parser to run.",
)
@click.option("--param", "params", multiple=True, help="Parser param as key=value.")
@click.option(
    "--pdf-dir",
    "pdf_dir",
    type=click.Path(exists=True, path_type=Path),
    default=DEFAULT_PDF_DIR,
    help="Path to directory of input PDFs.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_OUTPUT_DIR,
    help="Base output directory for extracted tables.",
)
@click.option(
    "--filter",
    "pdf_filter",
    default=None,
    help="Glob pattern matched against relative path stems (without extension) to select a subset of inputs.",
)
def parse(
    parser_name: str,
    params: tuple[str, ...],
    pdf_dir: Path,
    output_dir: Path,
    pdf_filter: str | None,
) -> None:
    """Run a parser on the input PDFs."""
    run_dir = run_parsing(
        parser_name,
        pdf_dir,
        base_output_dir=output_dir,
        params=_parse_params(params),
        pdf_filter=pdf_filter,
    )
    click.echo(f"Done. Extracted tables saved to {run_dir}")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--evaluator",
    "evaluator_name",
    required=True,
    type=click.Choice(EVALUATORS.keys(), case_sensitive=True),
    help="Name of the evaluator to use.",
)
@click.option(
    "--run-dir",
    "run_dir",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to a parsing run directory.",
)
@click.option(
    "--expected",
    "expected_dir",
    type=click.Path(exists=True, path_type=Path),
    default=DEFAULT_EXPECTED_DIR,
    help="Path to directory of expected/ground-truth tables.",
)
@click.option(
    "--filter",
    "pdf_filter",
    default=None,
    help="Glob pattern matched against relative path stems (without extension) to select a subset of expected tables.",
)
def evaluate(
    evaluator_name: str, run_dir: Path, expected_dir: Path, pdf_filter: str | None
) -> None:
    """Evaluate extracted tables against expected tables."""
    run_evaluation(evaluator_name, run_dir, expected_dir, pdf_filter=pdf_filter)
    click.echo(f"Done. Evaluation results saved to {run_dir}")


# ---------------------------------------------------------------------------
# run (parse + evaluate)
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--parser",
    "parser_name",
    required=True,
    type=click.Choice(PARSERS.keys(), case_sensitive=True),
    help="Name of the parser to run.",
)
@click.option(
    "--evaluator",
    "evaluator_name",
    required=True,
    type=click.Choice(EVALUATORS.keys(), case_sensitive=True),
    help="Name of the evaluator to use.",
)
@click.option("--param", "params", multiple=True, help="Parser param as key=value.")
@click.option(
    "--pdf-dir",
    "pdf_dir",
    type=click.Path(exists=True, path_type=Path),
    default=DEFAULT_PDF_DIR,
    help="Path to directory of input PDFs.",
)
@click.option(
    "--expected",
    "expected_dir",
    type=click.Path(exists=True, path_type=Path),
    default=DEFAULT_EXPECTED_DIR,
    help="Path to directory of expected/ground-truth tables.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_OUTPUT_DIR,
    help="Base output directory for extracted tables.",
)
@click.option(
    "--filter",
    "pdf_filter",
    default=None,
    help="Glob pattern matched against relative path stems (without extension) to select a subset of inputs.",
)
def run(
    parser_name: str,
    evaluator_name: str,
    params: tuple[str, ...],
    pdf_dir: Path,
    expected_dir: Path,
    output_dir: Path,
    pdf_filter: str | None,
) -> None:
    """Run parsing and evaluation in a single step."""
    run_dir = run_pipeline(
        parser_name,
        evaluator_name,
        pdf_dir,
        expected_dir=expected_dir,
        base_output_dir=output_dir,
        params=_parse_params(params),
        pdf_filter=pdf_filter,
    )
    click.echo(f"Done. Results saved to {run_dir}")
