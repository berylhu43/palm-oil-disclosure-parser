"""Parser that extracts tables using pdfplumber."""

import io

import pandas as pd
import pdfplumber

from palmwatch.common import EXPECTED_COLUMNS, normalize_and_filter_columns
from palmwatch.parser import Parser

_MIN_TABLE_ROWS = 2


class SimplePdfPlumberParser(Parser):
    """Parse tables from a PDF using pdfplumber and filter to expected columns."""

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract and combine tables from every page of a PDF.

        Args:
            pdf_bytes: The raw bytes of a PDF file.

        Returns:
            A DataFrame containing the extracted table.
        """
        table = []

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_table = page.extract_table()  # Extract table from the current page
                if page_table:  # Only extend if a table was successfully extracted
                    table.extend(page_table)

        table = [
            row
            for row in table
            if row and any(cell is not None and str(cell).strip() for cell in row)
        ]  # Remove completely empty rows

        if not table or len(table) < _MIN_TABLE_ROWS:
            return pd.DataFrame(
                columns=EXPECTED_COLUMNS
            )  # Return empty df with expected columns if no valid table is found

        out = pd.DataFrame(table[1:], columns=table[0])
        return normalize_and_filter_columns(out)
