"""Pure LLM parser: renders each PDF page as an image and uses a vision LLM to extract rows."""

import base64
import json
import time

import fitz
import pandas as pd
from litellm import completion
from litellm.types.utils import ModelResponse

from palmwatch.common import EXPECTED_COLUMNS
from palmwatch.parser import Parser

_EXPECTED_COLS_BULLET = "\n".join(f"  - {c}" for c in EXPECTED_COLUMNS)

_COLUMN_DETECT_TOOL = {
    "type": "function",
    "function": {
        "name": "report_columns",
        "description": "Report the table columns found in this page, mapped to standard names.",
        "parameters": {
            "type": "object",
            "properties": {
                "columns": {
                    "type": "array",
                    "description": (
                        "Ordered list of standard column names present in the table. "
                        "Only include names from the allowed list."
                    ),
                    "items": {"type": "string"},
                }
            },
            "required": ["columns"],
        },
    },
}


def _make_extraction_tool(columns: list[str]) -> dict:
    """Build an extraction tool schema with dict-based rows keyed by column name."""
    return {
        "type": "function",
        "function": {
            "name": "extract_rows",
            "description": "Submit all data rows extracted from the table visible in this page image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "description": (
                            "All data rows from the table on this page, not including the header row. "
                            "Return an empty list if there are no data rows on this page."
                        ),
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


class PureLLMParser(Parser):
    """Extracts tables purely from page images using a vision LLM, with no PDF text parsing.

    Two-pass approach:
      1. Send the first table page image to the LLM to identify which EXPECTED_COLUMNS
         are present and in what order.
      2. Send each page image (optionally split into horizontal strips) to the LLM to
         extract all data rows as dicts keyed by column name.
    """

    def __init__(
        self,
        model: str = "openrouter/google/gemini-2.5-flash",
        strips: int = 1,
        zoom: float = 2.0,
        provider_order: list[str] | None = None,
        max_retries: int = 3,
    ) -> None:
        """Initialize the PureLLMParser with model and rendering settings.

        Args:
        model: LiteLLM model string to use for vision inference.
        strips: Number of horizontal strips to split each page into.
        zoom: Zoom factor for page rendering (higher = better quality).
        provider_order: Preferred provider order for OpenRouter routing.
        max_retries: Number of retry attempts on transient errors.
        """
        self.model = model
        self.strips = strips
        self.zoom = zoom
        self.provider_order = provider_order or []
        self.max_retries = max_retries
        self.token_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    # ------------------------------------------------------------------
    # Image rendering
    # ------------------------------------------------------------------

    def _render_page_b64(self, page: fitz.Page) -> str:
        mat = fitz.Matrix(self.zoom, self.zoom)
        pix = page.get_pixmap(matrix=mat)
        return base64.b64encode(pix.tobytes("jpeg", jpg_quality=75)).decode()

    def _render_strip_b64(self, page: fitz.Page, y0_frac: float, y1_frac: float) -> str:
        r = page.rect
        clip = fitz.Rect(
            r.x0, r.y0 + y0_frac * r.height, r.x1, r.y0 + y1_frac * r.height
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(self.zoom, self.zoom), clip=clip)
        return base64.b64encode(pix.tobytes("jpeg", jpg_quality=75)).decode()

    # ------------------------------------------------------------------
    # LLM call with retry
    # ------------------------------------------------------------------

    def _completion(self, **kwargs) -> ModelResponse:
        """Call litellm completion with exponential backoff retry."""
        extra: dict = {"thinking": {"type": "disabled"}}
        if self.provider_order:
            extra["provider"] = {"order": self.provider_order, "allow_fallbacks": True}
        for attempt in range(self.max_retries):
            try:
                response = completion(
                    model=self.model,
                    temperature=0,
                    extra_body=extra,
                    **kwargs,
                )
                usage = getattr(response, "usage", None)
                if usage:
                    self.token_usage["prompt_tokens"] += (
                        getattr(usage, "prompt_tokens", 0) or 0
                    )
                    self.token_usage["completion_tokens"] += (
                        getattr(usage, "completion_tokens", 0) or 0
                    )
                return response
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait = 2**attempt
                    print(
                        f"[PureLLMParser] error: {e!r}, retrying in {wait}s ({attempt + 1}/{self.max_retries})"
                    )
                    time.sleep(wait)
                else:
                    raise

    # ------------------------------------------------------------------
    # LLM calls
    # ------------------------------------------------------------------

    def _detect_columns(self, page_b64: str) -> list[str]:
        """Ask the LLM to identify which EXPECTED_COLUMNS appear in the first table page."""
        prompt = (
            "You are looking at a page from a palm oil mill supply chain report.\n"
            "Identify the column headers of the table and map them to the standard names below.\n"
            "Only include columns that are actually present in the table.\n"
            "Return them in the order they appear left-to-right.\n\n"
            f"Allowed standard column names:\n{_EXPECTED_COLS_BULLET}"
        )
        response = self._completion(
            max_tokens=512,
            tools=[_COLUMN_DETECT_TOOL],
            tool_choice={"type": "function", "function": {"name": "report_columns"}},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{page_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
        return [c for c in args.get("columns", []) if c in EXPECTED_COLUMNS]

    def _extract_rows(self, image_b64: str, columns: list[str]) -> list[dict]:
        """Ask the LLM to extract all data rows from a page image as dicts."""
        cols_str = ", ".join(columns)
        prompt = (
            f"Extract all data rows from the table visible in this image.\n"
            f"The table columns are: {cols_str}\n\n"
            "Call `extract_rows` with every data row as an object keyed by column name. "
            "Do not include header rows. Return an empty list if there are no data rows."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        tool = _make_extraction_tool(columns)
        for _attempt in range(self.max_retries):
            response = self._completion(
                max_tokens=65536,
                tools=[tool],
                tool_choice={"type": "function", "function": {"name": "extract_rows"}},
                messages=messages,
            )
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason == "error":
                print("[PureLLMParser] finish_reason=error, skipping page")
                return []
            tool_calls = choice.message.tool_calls
            if not tool_calls:
                return []
            try:
                args = json.loads(tool_calls[0].function.arguments)
            except json.JSONDecodeError:
                return []
            return args.get("rows", [])
        return []

    # ------------------------------------------------------------------
    # First table page detection
    # ------------------------------------------------------------------

    def _find_first_table_page(self, doc: fitz.Document) -> int:
        """Return the index of the first page that appears to contain a table."""
        for i, page in enumerate(doc):
            if page.find_tables().tables or page.get_text().strip():
                return i
        return 0

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract the table from a PDF using a pure vision LLM approach.

        Args:
            pdf_bytes: Raw PDF bytes.

        Returns:
            DataFrame with columns mapped to EXPECTED_COLUMNS.
        """
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        first_page_idx = self._find_first_table_page(doc)

        # Pass 1: identify columns from the first table page
        first_page_b64 = self._render_page_b64(doc[first_page_idx])
        columns = self._detect_columns(first_page_b64)
        if not columns:
            return pd.DataFrame()

        # Pass 2: extract rows from every page starting from the first table page
        all_rows: list[dict] = []
        for page in doc[first_page_idx:]:
            if not page.get_text().strip():
                continue
            for s in range(self.strips):
                image_b64 = self._render_strip_b64(
                    page, s / self.strips, (s + 1) / self.strips
                )
                rows = self._extract_rows(image_b64, columns)
                all_rows.extend(rows)

        if not all_rows:
            return pd.DataFrame(columns=columns)

        data_frame = pd.DataFrame(all_rows)
        for col in columns:
            if col not in data_frame.columns:
                data_frame[col] = ""
        data_frame = data_frame[[c for c in columns if c in data_frame.columns]]
        return data_frame[
            data_frame.replace("", pd.NA).notna().any(axis=1)
        ].reset_index(drop=True)
