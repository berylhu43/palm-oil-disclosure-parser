"""I/O helpers for loading PDFs and saving/loading extracted tables."""

import json
import logging
from collections.abc import Iterator, Mapping
from pathlib import Path

import pandas as pd

from palmwatch.parser import ParseStatus

logger = logging.getLogger(__name__)


class LazyPdfMapping(Mapping):
    """A read-only mapping that discovers PDFs up front but loads each on demand.

    Keys are the relative path stems from the root directory (e.g.
    ``"colgate-palmolive/2020H1_colgate-palmolive"``).  Values are the raw
    PDF bytes, read only when accessed.
    """

    def __init__(self, directory: Path, glob_filter: str = "*") -> None:
        """Discover PDF paths under *directory*, filtered by *glob_filter*."""
        self._directory = directory
        self._paths: dict[str, Path] = {
            str(p.relative_to(directory).with_suffix("")): p
            for p in sorted(directory.rglob(f"{glob_filter}.pdf"))
        }

    def __getitem__(self, key: str) -> bytes:  # noqa: D105
        return self._paths[key].read_bytes()

    def __iter__(self) -> Iterator[str]:  # noqa: D105
        return iter(self._paths)

    def __len__(self) -> int:  # noqa: D105
        return len(self._paths)

    def __repr__(self) -> str:  # noqa: D105
        return f"LazyPdfMapping({self._directory}, {len(self)} PDFs)"


def load_pdfs(pdf_dir: Path, glob_filter: str = "*") -> LazyPdfMapping:
    """Lazily load all PDFs under *pdf_dir*.

    Args:
        pdf_dir: Root directory to search for PDFs.
        glob_filter: Glob pattern matched against relative path stems
            (without extension) to select a subset of PDFs.

    Returns a lazy mapping from relative stem keys to raw PDF bytes.
    PDFs are not read into memory until their value is accessed.
    """
    return LazyPdfMapping(pdf_dir, glob_filter=glob_filter)


def save_tables(
    tables: Mapping[str, pd.DataFrame | None],
    statuses: dict[str, ParseStatus],
    output_dir: Path,
) -> None:
    """Save extracted tables as CSV files and write ``statuses.json``.

    Each key becomes a relative file path (with ``.csv`` appended).
    Intermediate directories are created as needed.  Keys whose value is
    ``None`` are skipped.  If ``df.to_csv()`` raises, the error is logged
    and the corresponding status is set to
    :pyattr:`ParseStatus.ERROR`.

    After all tables have been processed, a ``statuses.json`` file is
    written into *output_dir* containing the final status values.
    """
    for key, df in tables.items():
        if df is None:
            continue
        file_path = output_dir / f"{key}.csv"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_csv(file_path, index=False)
        except Exception:
            logger.exception("Failed to save table for key '%s'", key)
            statuses[key] = ParseStatus.ERROR

    statuses_path = output_dir / "statuses.json"
    with statuses_path.open("w") as f:
        json.dump({k: v.value for k, v in statuses.items()}, f, indent=2)


def load_statuses(run_dir: Path) -> dict[str, str]:
    """Read ``statuses.json`` from a run directory.

    Returns a dict mapping keys to their status strings.
    """
    with (run_dir / "statuses.json").open() as f:
        return json.load(f)


def load_tables(table_dir: Path, glob_filter: str = "*") -> dict[str, pd.DataFrame]:
    """Load all CSV files under *table_dir* as pandas DataFrames.

    Args:
        table_dir: Root directory to search for CSV files.
        glob_filter: Glob pattern matched against relative path stems
            (without extension) to select a subset of tables.

    Returns a dict mapping relative stem keys to DataFrames.
    """
    tables = {}
    for p in sorted(table_dir.rglob(f"{glob_filter}.csv")):
        try:
            if p.stat().st_size <= 1:
                logger.warning("Skipping empty table file '%s'", p)
                continue
            tables[str(p.relative_to(table_dir).with_suffix(""))] = pd.read_csv(p)
        except Exception:
            logger.exception(
                "Failed to load table for key '%s'",
                str(p.relative_to(table_dir).with_suffix("")),
            )
            raise
    return tables
