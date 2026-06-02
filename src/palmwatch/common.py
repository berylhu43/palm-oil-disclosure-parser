"""Common utilities for the palmwatch project."""

import re

import pandas as pd

EXPECTED_COLUMNS = [
    "UML ID",
    "Mill Name",
    "Latitude",
    "Longitude",
    "Country",
    "Province",
    "District",
    "RSPO Status",
    "Mill Company Name",
    "Group Company Name",
    "Parent Company Name",
]

COLUMN_ALIASES = {
    "state/province": "Province",
    "state / province": "Province",
    "province/state": "Province",
    "province / state": "Province",
    "state": "Province",
    "company name": "Mill Company Name",
    "mill company": "Mill Company Name",
    "uml id number": "UML ID",
    "uml id no": "UML ID",
    "uml id no.": "UML ID",
    "uml": "UML ID",
    "latitude (decimal degree)": "Latitude",
    "latitude (decimal degrees)": "Latitude",
    "latitude decimal degree": "Latitude",
    "lat": "Latitude",
    "longitude (decimal degree)": "Longitude",
    "longitude (decimal degrees)": "Longitude",
    "longitude decimal degree": "Longitude",
    "lon": "Longitude",
    "lng": "Longitude",
    "rspo certification": "RSPO Status",
    "rspo": "RSPO Status",
    "parent company": "Parent Company Name",
    "group company": "Group Company Name",
}

_EXPECTED_LOWER = {c.lower(): c for c in EXPECTED_COLUMNS}


def normalize_column(name: object) -> str:
    """Map a raw column header to a canonical name from EXPECTED_COLUMNS.

    Collapses whitespace (including embedded newlines), matches
    case-insensitively against EXPECTED_COLUMNS, and applies a small
    alias table for common variants seen across companies (e.g.
    "State/Province" -> "Province", "UML ID number" -> "UML ID",
    "Latitude (Decimal Degree)" -> "Latitude").

    Args:
        name: A raw column label from an extracted table.

    Returns:
        The canonical column name if a match is found, otherwise the
        cleaned input string.
    """
    if not isinstance(name, str):
        return ""
    cleaned = re.sub(r"\s+", " ", name).strip()
    key = cleaned.lower()
    if key in COLUMN_ALIASES:
        return COLUMN_ALIASES[key]
    if key in _EXPECTED_LOWER:
        return _EXPECTED_LOWER[key]
    return cleaned


def normalize_and_filter_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column headers and keep only EXPECTED_COLUMNS.

    Safe to call on DataFrames that have duplicate or empty column
    labels: duplicates are collapsed (keeping the first occurrence)
    and empty labels are dropped by the EXPECTED_COLUMNS filter.

    Args:
        df: A DataFrame with raw column headers from a PDF parser.

    Returns:
        A DataFrame restricted to canonical EXPECTED_COLUMNS.
    """
    out = df.copy()
    out.columns = [normalize_column(c) for c in out.columns]
    out = out.loc[:, ~out.columns.duplicated()]
    return out.loc[:, out.columns.intersection(EXPECTED_COLUMNS)]
