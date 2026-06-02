"""Parser that extracts tables using Camelot (lattice + stream)."""

import tempfile
from pathlib import Path

import camelot
import pandas as pd

from palmwatch.common import EXPECTED_COLUMNS, normalize_column
from palmwatch.parser import Parser

# Default from Ferrero diagnostics sweep (week 03 notebook): finer ruling detection;
# Camelot library default is 15. Tunable via constructor for company-specific PDFs.
DEFAULT_CAMEL_LINE_SCALE_LATTICE = 40
_MIN_HEADER_ROWS = 2
_MIN_HEADER_OVERLAP = 3


class CamelotLatticeParser(Parser):
    """Extract tables from PDFs using Camelot's lattice mode.

    Lattice mode detects tables by looking for line-based borders drawn
    in the PDF.  Works best when tables have visible gridlines.

    Attributes:
        line_scale: Passed to Camelot ``read_pdf`` (lattice). Larger values
            detect finer ruling lines (see Camelot docs).
    """

    def __init__(self, line_scale: int = DEFAULT_CAMEL_LINE_SCALE_LATTICE) -> None:
        """Create a Camelot lattice parser.

        Args:
            line_scale: Lattice line-detection scale (library default 15).
        """
        self.line_scale = int(line_scale)

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract tables from every page using Camelot lattice mode.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        try:
            tables = camelot.read_pdf(
                tmp_path,
                pages="all",
                flavor="lattice",
                line_scale=self.line_scale,
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        if not tables:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        frames = [t.df for t in tables]
        combined = pd.concat(frames, ignore_index=True)
        return _clean_camelot_df(combined)


class CamelotStreamParser(Parser):
    """Extract tables from PDFs using Camelot's stream mode.

    Stream mode uses whitespace patterns to detect table boundaries.
    Works on tables without visible gridlines.

    Attributes:
        edge_tol: Passed through to Camelot ``read_pdf`` (stream flavor).
        row_tol: Passed through to Camelot ``read_pdf`` (stream flavor).
    """

    def __init__(
        self,
        edge_tol: int | None = None,
        row_tol: int | None = None,
    ) -> None:
        """Create a Camelot stream parser.

        Args:
            edge_tol: Optional Camelot stream ``edge_tol`` (defaults unset).
            row_tol: Optional Camelot stream ``row_tol``.
        """
        self.edge_tol = edge_tol
        self.row_tol = row_tol

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract tables from every page using Camelot stream mode.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        try:
            kw: dict[str, object] = {}
            if self.edge_tol is not None:
                kw["edge_tol"] = self.edge_tol
            if self.row_tol is not None:
                kw["row_tol"] = self.row_tol
            tables = camelot.read_pdf(tmp_path, pages="all", flavor="stream", **kw)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        if not tables:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        frames = [t.df for t in tables]
        combined = pd.concat(frames, ignore_index=True)
        return _clean_camelot_df(combined)


def _clean_camelot_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Promote the first row to header and filter to expected columns.

    Args:
        raw: Raw DataFrame from Camelot (numeric column names).

    Returns:
        A cleaned DataFrame with expected column names.
    """
    if raw.empty or len(raw) < _MIN_HEADER_ROWS:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    header_idx = None
    for i, row in raw.iterrows():
        normalized = [normalize_column(v) for v in row.to_numpy()]
        overlap = set(normalized) & set(EXPECTED_COLUMNS)
        if len(overlap) >= _MIN_HEADER_OVERLAP:
            header_idx = i
            break

    if header_idx is None:
        out = raw.copy()
        out.columns = [str(c).strip() for c in out.iloc[0]]
        out = out.iloc[1:].reset_index(drop=True)
    else:
        out = raw.copy()
        out.columns = [str(c).strip() for c in out.iloc[header_idx]]
        out = out.iloc[header_idx + 1 :].reset_index(drop=True)

    out = out.loc[:, out.columns.isin(EXPECTED_COLUMNS)]

    out = out[~out.apply(lambda row: all(str(v).strip() == "" for v in row), axis=1)]

    return out.reset_index(drop=True)
