"""Baseline evaluator that checks whether two tables are identical."""

from typing import Any

import pandas as pd

from palmwatch.evaluation import AbstractTableEvaluator


class TableEvaluator(AbstractTableEvaluator):
    """Evaluator that checks whether an extracted table exactly matches the expected table.

    Reports an overall identity check plus diagnostic details about shape
    and column-name agreement so students can quickly see *why* a table
    doesn't match.
    """

    def evaluate_table(
        self, extracted: pd.DataFrame, expected: pd.DataFrame
    ) -> dict[str, Any]:
        """Compare an extracted table against the expected table.

        Args:
            extracted: The table produced by a parser.
            expected: The ground-truth table.

        Returns:
            A dict with ``is_identical`` (bool) and diagnostic fields for
            shape match, column-name match, and per-column value agreement.
        """
        shapes_match = extracted.shape == expected.shape
        extracted_cols = list(extracted.columns)
        expected_cols = list(expected.columns)
        columns_match = extracted_cols == expected_cols

        matching_columns = sorted(set(extracted_cols) & set(expected_cols))
        match_rates_by_col = {}
        for column in matching_columns:
            match_rate = extracted[column].eq(expected[column]).mean()
            match_rates_by_col[column] = match_rate

        return {
            "is_identical": bool(extracted.equals(expected)),
            "shapes_match": shapes_match,
            "extracted_shape": list(extracted.shape),
            "expected_shape": list(expected.shape),
            "columns_match": columns_match,
            "matching_columns": matching_columns,
            "extra_columns": sorted(set(extracted_cols) - set(expected_cols)),
            "missing_columns": sorted(set(expected_cols) - set(extracted_cols)),
            "match_rates_by_col": match_rates_by_col,
        }
