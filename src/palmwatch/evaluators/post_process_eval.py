"""Evaluator that checks whether two tables are identical with post processing step to cast extracted table's col type to match with expected table's col type. Strip whitespace for both expected and extracted tables for matching."""

import json
import math
import re
from typing import Any

import pandas as pd

from palmwatch.evaluators.table_evaluator import TableEvaluator
from palmwatch.settings import DATA_DIR

_COORD_COLUMNS = {"Latitude", "Longitude"}

# Known ground-truth issues: map evaluation key → list of columns to exclude,
# or None to exclude the entire entry from the average accuracy calculation.
_GROUND_TRUTH_EXCLUSIONS: dict[str, list[str] | None] = {
    "colgate-palmolive/2018H1_colgate_palmolive": ["Latitude"],
    "friesland-campina/2020h1_friesland_campina": ["Mill Name", "Supplier"],
    "friesland-campina/2020h2_friesland_campina": ["Mill Name", "Supplier"],
    "friesland-campina/2022_friesland_campina": ["Mill Name", "Supplier"],
    "friesland-campina/2023_friesland_campina": ["Mill Name"],
    "general-mills/2022H1_general_mills": None,
    "nestle/2017H2_nestle": None,
    "nestle/2023_nestle": None,
    "procter-gamble/2021_procter___gamble": None,
    "reckitt-benckiser/2020_reckitt_benckiser": None,
    "reckitt-benckiser/2021_reckitt_benckiser": None,
}


def _dms_to_decimal(
    value: str | float | int | None, col: str | None = None
) -> float | None:
    r"""Convert a raw coordinate string to a decimal float.

    Handles plain decimals, direction-prefixed decimals (e.g. "N 151.134°",
    "E -5.094109°"), DMS strings (e.g. "3° 50' 18.52 \"S", "N 3° 52'"),
    and rejects UTM/projected coordinates (values with abs > 180).
    """
    if pd.isna(value) or str(value).strip() == "":
        return None
    value = str(value).strip()

    # Strip outer parentheses: (-2.542794) → -2.542794, (5.625) → 5.625
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()

    def in_range(d: float) -> bool:
        # Reject UTM/projected coordinates (always >> 180)
        # Accept swapped decimal degrees like 151° longitude in latitude column
        correct_degree = 180
        return abs(d) <= correct_degree

    # Plain decimal (period or European comma separator), with optional trailing °
    stripped = value.rstrip("°").strip()
    for candidate in (
        value,
        value.replace(",", "."),
        stripped,
        stripped.replace(",", "."),
    ):
        try:
            d = float(candidate)
            return d if in_range(d) else None
        except ValueError:
            pass

    # "N 151.134°" or "E -5.094109°" — decimal with direction prefix
    m = re.match(r"^([NSEW])\s*([-\d.]+)°?$", value, re.IGNORECASE)
    if m:
        direction, num = m.groups()
        d = abs(float(num))
        if direction.upper() in ("S", "W"):
            d = -d
        return d if in_range(d) else None

    # DMS: handles "N 3° 52'", "3° 50' 18.52 \"S", "5ᵒ 20' 14.28\" N", etc.
    m = re.search(
        r'([NSEWO])?\s*(\d+)[°ᵒº]\s*(\d+)[\'′]?\s*([\d.,]+)?[\s"″\'′]*([NSEWO])?',
        value,
        re.IGNORECASE,
    )
    if m:
        dir1, deg, mins, secs, dir2 = m.groups()
        direction = (dir1 or dir2 or "").upper()
        secs = (secs or "0").replace(",", ".")  # handle comma decimal separator
        d = float(deg) + float(mins) / 60 + float(secs) / 3600
        if direction in ("S", "W", "O"):  # O = Oeste (West)
            d = -d
        return d if in_range(d) else None

    return None


class PostprocessedTableEvaluator(TableEvaluator):
    """Table evaluator that normalizes extracted and expected tables before scoring.

    Applies column renaming via pdf_column_map, coordinate conversion to decimal degrees,
    and string cleaning before delegating to the parent TableEvaluator.
    """

    def __init__(self) -> None:
        """Initialize evaluator by loading pdf_column_map and column_map from DATA_DIR."""
        pdf_col_map_raw = json.loads((DATA_DIR / "pdf_column_map.json").read_text())
        col_map_raw = json.loads((DATA_DIR / "column_map.json").read_text())

        # Skip metadata keys (those starting with "_")
        self._pdf_column_map = {
            k: v for k, v in pdf_col_map_raw.items() if not k.startswith("_")
        }
        self._column_map = {
            k: v for k, v in col_map_raw.items() if not k.startswith("_")
        }
        self._canonical_columns = set(self._pdf_column_map.values())

    @staticmethod
    def _normalize_col_name(name: str) -> str:
        """Collapse newlines and extra whitespace in a column header."""
        return re.sub(r"\s+", " ", name.replace("\n", " ")).strip()

    _NA_STRINGS = frozenset({"na", "n/a", "nan", "none", "-", ""})

    @staticmethod
    def _vals_equal(a: object, b: object) -> bool:
        _na = frozenset({"na", "n/a", "nan", "none", "-", ""})

        def _is_empty(v: object) -> bool:
            if pd.isna(v):
                return True
            return str(v).strip().lower() in _na

        if _is_empty(a) and _is_empty(b):
            return True
        if _is_empty(a) or _is_empty(b):
            return False
        if isinstance(a, float) and isinstance(b, float):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return str(a).strip() == str(b).strip()

    def postprocess_single_table(
        self, extracted: pd.DataFrame, expected: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Normalize extracted and expected tables for comparison."""
        extracted = extracted.copy()
        expected = expected.copy()

        # Normalize and rename extracted columns using pdf_column_map,
        # then drop any column that didn't resolve to a canonical name
        rename_map = {}
        for col in extracted.columns:
            normalized = self._normalize_col_name(col)
            if normalized in self._pdf_column_map:
                rename_map[col] = self._pdf_column_map[normalized]
        extracted = extracted.rename(columns=rename_map)
        extracted = extracted[
            [col for col in extracted.columns if col in self._canonical_columns]
        ]

        # Normalize expected columns using column_map (handles variant header spellings)
        expected = expected.rename(columns=self._column_map)

        # Convert coordinate columns to decimal degrees before string cleaning
        for col in _COORD_COLUMNS & set(extracted.columns):
            extracted[col] = extracted[col].apply(
                lambda v, c=col: _dms_to_decimal(v, c)
            )
            extracted[col] = pd.to_numeric(extracted[col], errors="coerce")

        def clean_str_col(col: pd.Series) -> pd.Series:
            return (
                col.str.strip()
                .str.lower()
                .str.replace(r"\s+", " ", regex=True)
                .str.replace(r"[^\w\s]", "", regex=True)
                .str.strip()
            )

        for col in extracted.columns:
            if extracted[col].dtype == object:
                try:
                    extracted[col] = clean_str_col(extracted[col])
                except AttributeError:
                    pass
        for col in expected.columns:
            if expected[col].dtype == object:
                try:
                    expected[col] = clean_str_col(expected[col])
                except AttributeError:
                    pass
        for col in extracted.columns:
            if col in expected.columns:
                extracted[col] = extracted[col].astype(
                    expected[col].dtype, errors="ignore"
                )

        return extracted, expected

    def get_mismatches(
        self, extracted: pd.DataFrame, expected: pd.DataFrame
    ) -> pd.DataFrame:
        """Return a DataFrame of row/column mismatches between extracted and expected."""
        extracted, expected = self.postprocess_single_table(extracted, expected)
        matching_columns = sorted(set(extracted.columns) & set(expected.columns))

        ext = extracted[matching_columns].reset_index(drop=True)
        exp = expected[matching_columns].reset_index(drop=True)

        records = []
        for row_idx in range(min(len(ext), len(exp))):
            for col in matching_columns:
                ext_val = ext.loc[row_idx, col]
                exp_val = exp.loc[row_idx, col]
                if not self._vals_equal(ext_val, exp_val):
                    records.append(
                        {
                            "row_index": row_idx,
                            "column": col,
                            "extracted": ext_val,
                            "expected": exp_val,
                        }
                    )

        return pd.DataFrame(records)

    def evaluate_table(
        self, extracted: pd.DataFrame, expected: pd.DataFrame
    ) -> dict[str, Any]:
        """Postprocess both tables then delegate scoring to the parent evaluator."""
        extracted, expected = self.postprocess_single_table(extracted, expected)
        return super().evaluate_table(extracted, expected)

    @staticmethod
    def column_accuracy_summary(
        evaluation_results: dict[str, dict[str, Any]],
        exclusions: dict[str, list[str] | None] | None = None,
    ) -> pd.DataFrame:
        """Compute average match rate per column across all evaluated companies.

        Args:
            evaluation_results: Output of evaluate_all.
            exclusions: Map of evaluation key → columns to skip, or None to skip
                the entire entry. Defaults to _GROUND_TRUTH_EXCLUSIONS.

        Returns:
            DataFrame with columns ['column', 'avg_accuracy', 'num_companies'],
            sorted by avg_accuracy descending.
        """
        if exclusions is None:
            exclusions = _GROUND_TRUTH_EXCLUSIONS

        # First pass: collect scores from evaluated entries
        col_scores: dict[str, list[float]] = {}
        for key, result in evaluation_results.items():
            status = result.get("status")
            excluded_cols = exclusions.get(key, [])
            if excluded_cols is None:
                continue
            if status == "evaluated":
                for col, rate in result.get("match_rates_by_col", {}).items():
                    if col in excluded_cols:
                        continue
                    col_scores.setdefault(col, []).append(rate)
            elif status == "missing_from_extracted":
                # Failed extraction — count as 0% for all columns seen so far
                # (resolved in second pass below)
                col_scores.setdefault(key, [])  # placeholder

        # Second pass: for failed extractions, add 0 for every column seen
        all_cols = {
            col
            for key, result in evaluation_results.items()
            if result.get("status") == "evaluated"
            for col in result.get("match_rates_by_col", {}).keys()
        }
        for key, result in evaluation_results.items():
            if result.get("status") != "missing_from_extracted":
                continue
            excluded_cols = exclusions.get(key, [])
            if excluded_cols is None:
                continue
            for col in all_cols:
                if col not in (excluded_cols or []):
                    col_scores.setdefault(col, []).append(0.0)

        # Remove placeholder entries
        col_scores = {k: v for k, v in col_scores.items() if v}

        rows = [
            {
                "column": col,
                "avg_accuracy": sum(rates) / len(rates),
                "num_companies": len(rates),
            }
            for col, rates in col_scores.items()
        ]
        if not rows:
            return pd.DataFrame(columns=["column", "avg_accuracy", "num_companies"])
        return (
            pd.DataFrame(rows)
            .sort_values("avg_accuracy", ascending=False)
            .reset_index(drop=True)
        )

    @staticmethod
    def compute_token_stats(
        token_usage_per_company: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        """Compute per-company and average token usage from a extraction run.

        Args:
            token_usage_per_company: Mapping of company name to its token_usage dict
                ({"prompt_tokens": int, "completion_tokens": int}).

        Returns:
            Dict with "per_company" breakdown and "average" across all companies.
        """
        per_company = {
            company: {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            }
            for company, usage in token_usage_per_company.items()
        }
        n = len(per_company)
        if n == 0:
            avg = {"prompt_tokens": 0.0, "completion_tokens": 0.0}
        else:
            avg = {
                "prompt_tokens": sum(v["prompt_tokens"] for v in per_company.values())
                / n,
                "completion_tokens": sum(
                    v["completion_tokens"] for v in per_company.values()
                )
                / n,
            }
        return {"per_company": per_company, "average": avg}
