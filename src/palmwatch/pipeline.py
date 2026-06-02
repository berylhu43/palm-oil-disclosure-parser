"""High-level orchestration for PDF parsing and evaluation.

These functions are the primary entry-points for students, usable both
from notebooks and from the CLI.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from palmwatch.evaluation import get_evaluator
from palmwatch.io import load_pdfs, load_tables, save_tables
from palmwatch.parser import get_parser
from palmwatch.settings import DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_PDF_DIR = DATA_DIR / "pdfs"
DEFAULT_OUTPUT_DIR = DATA_DIR / "extracted_tables"
DEFAULT_EXPECTED_DIR = DATA_DIR / "expected_tables"


def run_parsing(
    parser_name: str,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    base_output_dir: Path = DEFAULT_OUTPUT_DIR,
    params: dict[str, Any] | None = None,
    pdf_filter: str | None = None,
) -> Path:
    """Load PDFs, run a parser, save extracted tables and metadata.

    Args:
        parser_name: Name of the Parser subclass to use.
        pdf_dir: Path to the directory of input PDFs.
        base_output_dir: Base output directory.  A timestamped subdirectory
            will be created under ``base_output_dir / parser_name``.
        params: Optional dict of keyword arguments to pass to the parser
            constructor.
        pdf_filter: Optional glob pattern matched against relative path
            stems (without extension) to select a subset of input PDFs.

    Returns:
        The path to the run directory.
    """
    logger.info("Loading PDFs from %s", pdf_dir)
    pdfs = load_pdfs(pdf_dir, glob_filter=pdf_filter or "*")

    logger.info("Running parser: %s", parser_name)
    parser_cls = get_parser(parser_name)
    parser = parser_cls(**(params or {}))

    tables = {}
    statuses = {}
    token_usage_per_company: dict[str, dict] = {}
    for key, pdf_bytes in tqdm(
        pdfs.items(), desc=f"Parsing ({parser_name})", unit="pdf"
    ):
        print(f"Processing: {key}")
        tables[key], statuses[key] = parser.parse_pdf_wrapper(pdf_bytes)
        if hasattr(parser, "token_usage"):
            token_usage_per_company[key] = parser.token_usage.copy()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base_output_dir / parser_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    save_tables(tables, statuses, run_dir)
    logger.info("Saved %d tables to %s", len(tables), run_dir)

    if token_usage_per_company:
        token_usage_path = run_dir / "token_usage.json"
        with token_usage_path.open("w") as f:
            json.dump(token_usage_per_company, f, indent=2)
        logger.info("Saved token usage to %s", token_usage_path)

    run_metadata = {
        **parser.metadata(),
        "pdf_filter": pdf_filter,
    }
    metadata_path = run_dir / "metadata.json"
    with metadata_path.open("w") as f:
        json.dump(run_metadata, f, indent=2)
    logger.info("Saved metadata to %s", metadata_path)

    return run_dir


def run_evaluation(
    evaluator_name: str,
    run_dir: Path,
    expected_dir: Path,
    pdf_filter: str | None = None,
) -> Path:
    """Run an evaluator comparing extracted tables against expected tables.

    Writes ``evaluation.json`` and any plots directly into *run_dir*.

    Args:
        evaluator_name: Name of the AbstractTableEvaluator subclass to use.
        run_dir: Path to the parsing run directory (contains extracted tables).
        expected_dir: Path to the directory of expected/ground-truth tables.
        pdf_filter: Optional glob pattern matched against relative path
            stems (without extension) to restrict expected tables to the
            same subset used during parsing.

    Returns:
        The path to the run directory.
    """
    logger.info("Running evaluator: %s", evaluator_name)
    evaluator_cls = get_evaluator(evaluator_name)
    evaluator = evaluator_cls()

    extracted = load_tables(run_dir)
    expected = load_tables(expected_dir, glob_filter=pdf_filter or "*")

    results = evaluator.evaluate_all(extracted, expected)

    eval_path = run_dir / "evaluation.json"
    with eval_path.open("w") as f:
        json.dump(results, f)
    logger.info("Saved evaluation results to %s", run_dir)

    if hasattr(evaluator, "column_accuracy_summary"):
        accuracy_df = evaluator.column_accuracy_summary(results)
        accuracy_path = run_dir / "column_accuracy.json"
        accuracy_df.to_json(accuracy_path, orient="records", indent=2)
        logger.info("Saved column accuracy summary to %s", accuracy_path)

    token_usage_path = run_dir / "token_usage.json"
    if token_usage_path.exists():
        from palmwatch.evaluators.post_process_eval import PostprocessedTableEvaluator

        with token_usage_path.open() as f:
            token_usage_per_company = json.load(f)
        token_stats = PostprocessedTableEvaluator.compute_token_stats(
            token_usage_per_company
        )
        token_stats_path = run_dir / "token_stats.json"
        with token_stats_path.open("w") as f:
            json.dump(token_stats, f, indent=2)
        logger.info("Saved token stats to %s", token_stats_path)

    plots = evaluator.make_plots(results)
    for name, fig in plots.items():
        fig.savefig(run_dir / f"{name}.png")
        logger.info("Saved plot %s.png to %s", name, run_dir)

    return run_dir


def run_pipeline(
    parser_name: str,
    evaluator_name: str,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    *,
    expected_dir: Path,
    base_output_dir: Path = DEFAULT_OUTPUT_DIR,
    params: dict[str, Any] | None = None,
    pdf_filter: str | None = None,
) -> Path:
    """Run parsing followed by evaluation.

    Args:
        parser_name: Name of the Parser subclass to use.
        evaluator_name: Name of the AbstractTableEvaluator subclass to use.
        pdf_dir: Path to the directory of input PDFs.
        expected_dir: Path to the directory of expected/ground-truth tables.
        base_output_dir: Base output directory.
        params: Optional dict of keyword arguments to pass to the parser
            constructor.
        pdf_filter: Optional glob pattern matched against relative path
            stems (without extension) to select a subset of input PDFs.

    Returns:
        The path to the run directory.
    """
    run_dir = run_parsing(
        parser_name, pdf_dir, base_output_dir, params=params, pdf_filter=pdf_filter
    )
    run_evaluation(evaluator_name, run_dir, expected_dir, pdf_filter=pdf_filter)
    return run_dir
