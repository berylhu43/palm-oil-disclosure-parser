"""Example parser that returns an empty DataFrame."""

import pandas as pd

from palmwatch.parser import Parser


class ExampleParser(Parser):
    """A placeholder parser that ignores the PDF and returns an empty table."""

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Return an empty DataFrame regardless of input.

        Args:
            pdf_bytes: The raw bytes of a PDF file (unused).

        Returns:
            An empty DataFrame.
        """
        return pd.DataFrame()
