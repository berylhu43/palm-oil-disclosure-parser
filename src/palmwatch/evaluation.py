"""Abstract base class and discovery helpers for table evaluators."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from palmwatch.register import discover_subclasses, get_subclass


class EvaluationStatus(StrEnum):
    """Why a particular key could not be evaluated."""

    EVALUATED = "evaluated"
    MISSING_FROM_EXTRACTED = "missing_from_extracted"
    MISSING_FROM_EXPECTED = "missing_from_expected"


class AbstractTableEvaluator(ABC):
    """Abstract base class for evaluators that compare extracted vs. expected tables."""

    @abstractmethod
    def evaluate_table(
        self, extracted: pd.DataFrame, expected: pd.DataFrame
    ) -> dict[str, Any]:
        """Compare a single extracted table against the expected table.

        Args:
            extracted: The table produced by a parser.
            expected: The ground-truth table.

        Returns:
            A dict of evaluation metrics for this table pair.
        """

    def make_plots(self, evaluation_results: dict[str, Any]) -> dict[str, plt.Figure]:
        """Make plots for the evaluation results.

        Returns:
            A dict mapping plot name to matplotlib Figure.
        """
        return {}

    def evaluate_all(
        self,
        extracted: Mapping[str, pd.DataFrame],
        expected: Mapping[str, pd.DataFrame],
    ) -> dict[str, dict[str, Any]]:
        """Evaluate all extracted tables against the expected tables.

        Args:
            extracted: A dict mapping keys to extracted DataFrames.
            expected: A dict mapping keys to expected/ground-truth DataFrames.

        Returns:
            A dict mapping keys to evaluation result dicts.
        """
        evaluation_results = {}
        for k in set(extracted.keys()) | set(expected.keys()):
            if k not in extracted.keys():
                evaluation_results[k] = {
                    "status": EvaluationStatus.MISSING_FROM_EXTRACTED
                }
            elif k not in expected.keys():
                evaluation_results[k] = {
                    "status": EvaluationStatus.MISSING_FROM_EXPECTED
                }
            else:
                evaluation_results[k] = {
                    "status": EvaluationStatus.EVALUATED,
                    **self.evaluate_table(extracted[k], expected[k]),
                }
        return evaluation_results


def discover_evaluators() -> dict[str, type]:
    """Discover all concrete AbstractTableEvaluator subclasses in the evaluators package."""
    from palmwatch import evaluators as pkg

    return discover_subclasses(pkg, AbstractTableEvaluator)


def get_evaluator(name: str) -> type:
    """Get a specific AbstractTableEvaluator subclass by class name."""
    from palmwatch import evaluators as pkg

    return get_subclass(name, pkg, AbstractTableEvaluator, label="evaluator")
