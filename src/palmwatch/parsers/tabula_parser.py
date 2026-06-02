"""Parser that extracts tables using tabula-py (Java-based)."""

import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import tabula

from palmwatch.common import (
    EXPECTED_COLUMNS,
    normalize_and_filter_columns,
    normalize_column,
)
from palmwatch.parser import Parser

MIN_COL_OVERLAP = 3


def _known_overlap(labels: list[str]) -> int:
    """Count how many labels map to an EXPECTED_COLUMNS name after normalization."""
    normalized = {normalize_column(c) for c in labels}
    return len(normalized & set(EXPECTED_COLUMNS))


class TabulaLatticeParser(Parser):
    """Extract tables from PDFs using tabula-py's lattice mode.

    Lattice mode detects tables bounded by ruling lines in the PDF.
    """

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract tables from every page using tabula lattice mode.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        return _run_tabula(pdf_bytes, lattice=True)


class TabulaStreamParser(Parser):
    """Extract tables from PDFs using tabula-py's stream mode.

    Stream mode infers table structure from whitespace gaps.
    """

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract tables from every page using tabula stream mode.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        return _run_tabula(pdf_bytes, stream=True)


def _run_tabula(pdf_bytes: bytes, **kwargs: bool) -> pd.DataFrame:
    """Write bytes to a temp file, run tabula, and clean up.

    Args:
        pdf_bytes: Raw PDF bytes.
        **kwargs: Passed through to ``tabula.read_pdf`` (e.g. lattice / stream).

    Returns:
        Cleaned DataFrame.
    """
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        tables = tabula.read_pdf(tmp_path, pages="all", multiple_tables=True, **kwargs)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return _clean_tabula_tables(tables)


def _clean_tabula_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine and clean tables returned by tabula-py.

    Tabula treats page-continuation tables as separate DataFrames.
    From page 2 onward the first data row often becomes the header.
    This function finds the real header, re-labels every table by
    column position, and concatenates them.

    Args:
        tables: List of DataFrames returned by ``tabula.read_pdf``.

    Returns:
        A single cleaned DataFrame with expected column names.
    """
    if not tables:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    dominant_ncols = Counter(t.shape[1] for t in tables if not t.empty).most_common(1)[
        0
    ][0]

    canonical = _find_canonical_header(tables, dominant_ncols)

    aligned: list[pd.DataFrame] = []
    for t in tables:
        aligned_df = _align_table(t, canonical, dominant_ncols)
        if not aligned_df.empty:
            aligned.append(aligned_df)

    if not aligned:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    combined = pd.concat(aligned, ignore_index=True)
    combined = normalize_and_filter_columns(combined)
    combined = combined.dropna(how="all").reset_index(drop=True)
    combined = combined[
        ~combined.apply(
            lambda row: all(str(v).strip() in ("", "nan") for v in row), axis=1
        )
    ]
    return combined.reset_index(drop=True)


def _find_canonical_header(tables: list[pd.DataFrame], target_ncols: int) -> list[str]:
    """Determine the canonical column names for *target_ncols* columns.

    Strategy (in priority order):
    1. Column names of a table that already has *target_ncols* known columns.
    2. First data row with exactly *target_ncols* non-null known values.
    3. Merge column names + first-row values: use the first-row value when
       present, else the column name (skipping ``Unnamed:`` placeholders).
       This handles stream-mode tables where the real header is split
       across the column-name row and the first data row.
    4. Fall back to column names of the first *target_ncols*-wide table.

    Args:
        tables: List of DataFrames from tabula.
        target_ncols: Expected number of columns.

    Returns:
        A list of *target_ncols* column name strings.
    """
    for t in tables:
        if t.shape[1] != target_ncols:
            continue
        cols = [str(c).strip() for c in t.columns]
        if _known_overlap(cols) >= MIN_COL_OVERLAP:
            return cols

    for t in tables:
        if t.empty:
            continue
        first = [str(v).strip() for v in t.iloc[0].to_numpy() if pd.notna(v)]
        if (
            len(first) == target_ncols
            and len(set(first) & set(EXPECTED_COLUMNS)) >= MIN_COL_OVERLAP
        ):
            return first

    for t in tables:
        if t.empty:
            continue
        merged = _merge_header_rows(t)
        if (
            len(merged) == target_ncols
            and len(set(merged) & set(EXPECTED_COLUMNS)) >= MIN_COL_OVERLAP
        ):
            return merged

    for t in tables:
        if t.shape[1] == target_ncols:
            return [str(c).strip() for c in t.columns]

    return [f"col_{i}" for i in range(target_ncols)]


def _merge_header_rows(table: pd.DataFrame) -> list[str]:
    """Build a header by combining column names and first-row values.

    For each position, prefer the first-row value when it is non-null;
    otherwise use the column name if it is not an ``Unnamed:`` placeholder.
    Positions that are null in both are skipped, which collapses
    stream-mode padding columns.

    Args:
        table: A single DataFrame whose first row may contain headers.

    Returns:
        A list of header strings (may be shorter than the table width).
    """
    header: list[str] = []
    for col_name, first_val in zip(table.columns, table.iloc[0]):
        col_str = str(col_name).strip()
        if pd.notna(first_val) and str(first_val).strip():
            header.append(str(first_val).strip())
        elif not col_str.startswith("Unnamed"):
            header.append(col_str)
    return header


def _align_table(
    table: pd.DataFrame,
    canonical: list[str],
    target_ncols: int,
) -> pd.DataFrame:
    """Re-label a single table to use *canonical* column names.

    Args:
        table: A single DataFrame from tabula.
        canonical: The canonical column names.
        target_ncols: Expected number of columns.

    Returns:
        A DataFrame with canonical column names, or empty if
        the table cannot be aligned.
    """
    if table.empty:
        return pd.DataFrame(columns=canonical)

    if table.shape[1] == target_ncols:
        cols = [str(c).strip() for c in table.columns]
        has_known_header = len(set(cols) & set(EXPECTED_COLUMNS)) >= MIN_COL_OVERLAP
        if has_known_header:
            table.columns = cols
            return table

        header_row = pd.DataFrame([cols], columns=canonical)
        table.columns = canonical
        return pd.concat([header_row, table], ignore_index=True)

    merged = _merge_header_rows(table)
    if len(merged) == target_ncols:
        non_null = [
            i
            for i, (cn, fv) in enumerate(zip(table.columns, table.iloc[0]))
            if (pd.notna(fv) and str(fv).strip())
            or not str(cn).strip().startswith("Unnamed")
        ]
        subset = table.iloc[1:, non_null].reset_index(drop=True)
        subset.columns = canonical
        return subset

    return pd.DataFrame(columns=canonical)
