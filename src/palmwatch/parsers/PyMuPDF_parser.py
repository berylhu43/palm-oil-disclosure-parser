"""Parser that extracts tables using PyMuPDF."""

import re

import fitz
import pandas as pd

from palmwatch.parser import Parser


class PyMuPDFParser(Parser):
    """Parse tables from a PDF using PyMuPDF and filter to expected columns."""

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract table data from a PDF and return it as a DataFrame.

        Uses PyMuPDF's find_tables to detect and extract tables page by page.
        Column structure is inferred from the first table found; subsequent pages
        apply the same column mask to drop unnamed filler columns (e.g. Col0, Col1)
        and skip repeated header rows.

        Args:
        pdf_bytes: Raw PDF file content as bytes.

        Returns:
        DataFrame containing all extracted rows across all pages,
        with unnamed columns removed and duplicate headers dropped.
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        all_dfs = []
        columns = None
        col_mask = None

        for _i, page in enumerate(doc):
            tables = page.find_tables(snap_x_tolerance=3, snap_y_tolerance=3).tables
            for table in tables:
                parse_df = table.to_pandas()
                if columns is None:
                    col_mask = [not re.match(r"^Col\d+$", c) for c in parse_df.columns]
                    parse_df = parse_df.loc[:, col_mask]
                    columns = parse_df.columns
                    all_dfs.append(parse_df)
                else:
                    raw = table.extract()
                    raw = [[v for v, keep in zip(row, col_mask) if keep] for row in raw]
                    raw = [row for row in raw if row != list(columns)]
                    if raw:
                        parse_df = pd.DataFrame(raw, columns=columns)
                        all_dfs.append(parse_df)

        combined_df = pd.concat(all_dfs, ignore_index=True)

        return combined_df
