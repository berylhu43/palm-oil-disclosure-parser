"""Pure LLM vision parser — no OCR, no pdfplumber. Page images → LLM → DataFrame."""

import base64
import json
import os
import re
import time

import fitz
import pandas as pd
from litellm import completion
from litellm.types.utils import ModelResponse

from palmwatch.common import EXPECTED_COLUMNS, normalize_and_filter_columns
from palmwatch.parser import Parser
from palmwatch.settings import DATA_DIR

SSL_RETRY_ATTEMPTS = 2


def _load_column_maps() -> tuple[dict[str, str], dict[str, str]]:
    path = DATA_DIR / "pdf_column_map.json"
    if not path.exists():
        return {}, {}
    with path.open() as f:
        raw = json.load(f)
    column_map = {k: v for k, v in raw.items() if not k.startswith("_")}
    return column_map, {k.lower(): v for k, v in column_map.items()}


def _make_extraction_tool(columns: list[str] = EXPECTED_COLUMNS) -> dict:
    return {
        "type": "function",
        "function": {
            "name": "extract_rows",
            "description": "Extract all visible palm oil mill table rows from the page image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "description": "Every visible data row from the table, excluding the header.",
                        "items": {
                            "type": "object",
                            "properties": {
                                col: {"type": ["string", "number", "null"]}
                                for col in columns
                            },
                        },
                    }
                },
                "required": ["rows"],
            },
        },
    }


def _build_prompt(schema_hint: str = "", column_map: dict | None = None) -> str:
    if column_map is None:
        column_map = {}
    schema_section = (
        f"\nThis PDF uses these columns: {schema_hint}\n"
        "Extract data into ONLY these columns. Ignore any column headers on this page — map each data column positionally or semantically to the columns above.\n"
        if schema_hint
        else "\n" + "\n".join(f'- "{k}" → "{v}"' for k, v in column_map.items()) + "\n"
    )
    return f"""
    This image contains a palm oil mill supplier table.
    {schema_section}
    Extract EVERY visible data row from the table. Do not skip any rows.

    The table may use any subset of these columns:
    {EXPECTED_COLUMNS}

    Rules:
    - Extract EVERY SINGLE visible data row. Count the rows visually before returning — if you see N rows in the table, you must return exactly N rows.
    - Do not skip rows that are partially visible, continuation rows, or rows at the bottom of the page.
    - Extract only data rows — ignore title text, footnotes, and page labels.
    - Use null for any field not present in the table.
    - Convert decimal commas to decimal points (e.g. "-1,96389" → -1.96389).
    - Convert DMS coordinates to decimal degrees (e.g. "2° 39' 5\\"N" → 2.651389).
    - Latitude and Longitude must be numeric (N/E positive, S/W negative).
    - Do not invent rows that are not visible.
    - RSPO Status must contain a certification status string (e.g. "RSPO Certified, IP", "Not certified", "MB"). Never put a country name in RSPO Status.
    - Country must contain a country name (e.g. "Indonesia", "Malaysia"). Never put a certification string in Country.
    """


class LLMVisionParser(Parser):
    """Pure LLM vision parser.

    Renders each relevant page to an image and sends it to an LLM
    for row extraction. No OCR or pdfplumber involved.

    Useful for PDFs where table structure is non-standard (borderless,
    schema varies by page, headers missing from continuation pages).
    """

    def __init__(self, model: str = "google/gemini-2.5-flash") -> None:
        """Initialize the Gemini 2.5 vision parser."""
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        self._column_map, self._column_map_lower = _load_column_maps()
        self._header_phrases = {k.lower() for k in self._column_map} | {
            col.lower() for col in EXPECTED_COLUMNS
        }

    @staticmethod
    def _normalize_cyrillic(val: object) -> object:
        if isinstance(val, str):
            return val.translate(
                str.maketrans(
                    "АВЕКМНОРСТХІаеорсх",
                    "ABEKMHOPCTXIaeopcx",
                )
            )
        return val

    def _map_column(self, header: str) -> str:
        h = header.strip()
        return self._column_map.get(h) or self._column_map_lower.get(h.lower(), h)

    def _completion(self, **kwargs: object) -> ModelResponse:
        for attempt in range(3):
            try:
                return completion(
                    model=f"openrouter/{self.model}",
                    api_key=self.api_key,
                    temperature=0,
                    max_tokens=16000,
                    **kwargs,
                )
            except Exception as e:
                if attempt < SSL_RETRY_ATTEMPTS and "ssl" in str(e).lower():
                    wait = 2**attempt
                    print(f"[LLM] SSL error, retrying in {wait}s... ({attempt + 1}/3)")
                    time.sleep(wait)
                else:
                    raise

    @staticmethod
    def _tool_args(response: ModelResponse) -> dict:
        msg = response.choices[0].message
        if getattr(msg, "tool_calls", None):
            raw = msg.tool_calls[0].function.arguments or "{}"
            return json.loads(raw)
        content = re.sub(r"```(?:json)?", "", msg.content or "").strip().strip("`")
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            print(f"[LLM] could not parse response: {content[:120]}")
            return {}

    @staticmethod
    def _render_page_b64(page: fitz.Page) -> str:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        return base64.b64encode(pix.tobytes("png")).decode("utf-8")

    def _discover_schema(self, page: fitz.Page) -> str:
        """Discover canonical column names from the header page.

        Asks the LLM for raw column headers, then maps each through
        pdf_column_map.json to get the canonical names for this file.
        """
        image_b64 = self._render_page_b64(page)
        print(f"[LLM] discovering schema from page {page.number + 1}")
        response = self._completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                        {
                            "type": "text",
                            "text": "List the column headers of the table in this image, in order, comma-separated. Return only the header names, nothing else.",
                        },
                    ],
                }
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        print(f"[LLM] raw headers: {raw}")
        canonical = [self._map_column(h) for h in raw.split(",") if h.strip()]
        schema = ", ".join(canonical)
        print(f"[LLM] canonical schema: {schema}")
        return schema

    def _extract_page(
        self,
        page: fitz.Page,
        schema_hint: str = "",
        columns: list[str] = EXPECTED_COLUMNS,
    ) -> list[dict]:
        image_b64 = self._render_page_b64(page)
        print(f"[LLM] extracting page {page.number + 1}")
        response = self._completion(
            tools=[_make_extraction_tool(columns)],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                        {
                            "type": "text",
                            "text": _build_prompt(schema_hint, self._column_map),
                        },
                    ],
                }
            ],
        )
        args = self._tool_args(response)
        rows = args.get("rows", [])
        if columns != EXPECTED_COLUMNS:
            rows = [{k: v for k, v in row.items() if k in columns} for row in rows]
        print(f"[LLM] page {page.number + 1}: {len(rows)} rows")
        return rows

    @staticmethod
    def _fix_swapped_rspo_country(df: pd.DataFrame) -> pd.DataFrame:
        """Swap Country and RSPO Status values back when the LLM puts them in the wrong column."""
        if "Country" not in df.columns or "RSPO Status" not in df.columns:
            return df
        rspo_pattern = re.compile(
            r"certified|not certified|\bMB\b|\bSG\b|\bIP\b|\bRSPO\b", re.IGNORECASE
        )
        for i, row in df.iterrows():
            country_val = str(row["Country"] or "")
            rspo_val = str(row["RSPO Status"] or "")
            if rspo_pattern.search(country_val) and not rspo_pattern.search(rspo_val):
                df.loc[i, "Country"] = rspo_val
                df.loc[i, "RSPO Status"] = country_val
        return df

    def _should_keep_page(
        self, page: fitz.Page, seen_header: bool
    ) -> tuple[bool, bool]:
        """Return (keep, seen_header). Filters to pages that contain table data."""
        text = page.get_text("text").lower()
        has_header = any(phrase in text for phrase in self._header_phrases)
        if has_header:
            seen_header = True
        # Before the header page: skip pages that don't look like table pages.
        # After the header page: include all pages — mill names don't always contain
        # the word "mill" (e.g. Sime Darby "(SOU XX)" mills, "LADANG SABAH", etc.).
        # The LLM extraction prompt already ignores header rows on continuation pages.
        keep = seen_header
        return keep, seen_header

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract rows from a PDF using Gemini 2.5 vision parsing."""
        all_rows: list[dict] = []
        seen_header = False
        schema_hint = ""
        schema_cols: list[str] = EXPECTED_COLUMNS

        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            print(f"[LLM] total pages: {len(doc)}")
            for page in doc:
                keep, seen_header = self._should_keep_page(page, seen_header)
                if not keep:
                    print(f"[LLM] skipping page {page.number + 1}")
                    continue
                if not schema_hint:
                    schema_hint = self._discover_schema(page)
                    schema_cols = [
                        c for c in schema_hint.split(", ") if c in EXPECTED_COLUMNS
                    ]
                    if not schema_cols:
                        schema_cols = EXPECTED_COLUMNS
                all_rows.extend(self._extract_page(page, schema_hint, schema_cols))

        print(f"[LLM] total rows extracted: {len(all_rows)}")

        if not all_rows:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        result_df = pd.DataFrame(all_rows)
        result_df = normalize_and_filter_columns(result_df)
        result_df = result_df.replace(
            {"": None, "nan": None, "NaN": None, "None": None}
        )
        result_df = result_df.map(self._normalize_cyrillic)
        result_df = self._fix_swapped_rspo_country(result_df)

        for col in ["Latitude", "Longitude"]:
            if col in result_df.columns:
                result_df[col] = (
                    result_df[col]
                    .astype(str)
                    .str.replace(",", ".", regex=False)
                    .replace({"None": None, "nan": None})
                )
                result_df[col] = pd.to_numeric(result_df[col], errors="coerce")

        ordered = [c for c in EXPECTED_COLUMNS if c in result_df.columns]
        return (
            result_df[ordered]
            .dropna(axis=1, how="all")
            .dropna(how="all")
            .reset_index(drop=True)
        )
