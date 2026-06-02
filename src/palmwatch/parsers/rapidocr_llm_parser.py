"""RapidOCR parser with LLM repair / extraction fallback using LiteLLM tools."""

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
from palmwatch.parsers.rapidocr_parser import RapidOCRParser

SSL_RETRY_ATTEMPTS = 2
MIN_COORD_FILL_RATE = 0.8
MAX_FUSED_TOKEN_LENGTH = 14
MAX_FUSED_NAME_RATE = 0.15


def _make_repair_tool(columns: list[str]) -> dict:
    """Build the tool schema used to repair OCR-extracted rows via the LLM."""
    return {
        "type": "function",
        "function": {
            "name": "repair_rows",
            "description": "Return repaired palm oil mill table rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                col: {"type": ["string", "number", "null"]}
                                for col in columns
                            },
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["rows"],
            },
        },
    }


def _make_extraction_tool() -> dict:
    """Build the tool schema used to extract rows from a page image via the LLM."""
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
                                for col in EXPECTED_COLUMNS
                            },
                        },
                    }
                },
                "required": ["rows"],
            },
        },
    }


class RapidOCRLLMParser(Parser):
    """Hybrid parser that runs RapidOCRParser first, then falls back to an LLM via OpenRouter when the OCR output is empty or low quality.

    Fallback cascade:
      1. RapidOCR extracts the table.
      2. If the result is empty  → LLM image extraction (page-by-page vision).
      3. If the result is messy  → LLM text repair (chunked, 100 rows at a time).
      4. Otherwise               → return RapidOCR output as-is.

    Quality checks that trigger the LLM repair path:
      - Fewer than min_rows rows extracted.
      - Latitude or Longitude fill rate below 80% (e.g. unparseable DMS coords).
      - More than 20% of Mill Name values contain a token longer than 14 chars
        (signal that OCR fused adjacent words, e.g. "ABDIBUDIMULIA").
      - Overall key-column fill rate below min_nonempty_ratio.
    """

    def __init__(
        self,
        model: str = "google/gemini-2.5-flash",
        min_rows: int = 5,
        min_nonempty_ratio: float = 0.5,
    ) -> None:
        """Args:

        model: OpenRouter model identifier (without the "openrouter/" prefix).
        min_rows: Minimum acceptable number of extracted rows.
        min_nonempty_ratio: Minimum fraction of key columns that must be
            non-empty for the output to be considered acceptable.
        """
        self._rapid_parser = RapidOCRParser()
        self.model = model
        self.min_rows = min_rows
        self.min_nonempty_ratio = min_nonempty_ratio

        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        self.token_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    def _completion(self, **kwargs: object) -> ModelResponse:
        """Call the LLM via LiteLLM's OpenRouter provider.

        Uses the openrouter/ model prefix so LiteLLM routes to the correct
        endpoint automatically — do not also pass api_base, as that causes
        URL construction conflicts for some model families.
        """
        print(f"[LLM] calling model: {self.model}")
        for attempt in range(3):
            try:
                response = completion(
                    model=f"openrouter/{self.model}",
                    api_key=self.api_key,
                    temperature=0,
                    max_tokens=16000,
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
                if attempt < SSL_RETRY_ATTEMPTS and "ssl" in str(e).lower():
                    wait = 2**attempt
                    print(f"[LLM] SSL error, retrying in {wait}s... ({attempt + 1}/3)")
                    time.sleep(wait)
                else:
                    raise

    @staticmethod
    def _tool_args(response: ModelResponse) -> dict:
        """Extract the tool call arguments from an LLM response.

        Tries the structured tool_calls field first. Falls back to parsing
        the message content as JSON for models that return plain text instead
        of a structured tool call.
        """
        msg = response.choices[0].message

        if getattr(msg, "tool_calls", None):
            tool_call = msg.tool_calls[0]
            raw_args = tool_call.function.arguments or "{}"
            args = json.loads(raw_args)
            if not args:
                print(f"[LLM] tool called but args empty. Raw: {raw_args}")
            return args

        # Fallback: some models return JSON text instead of a tool call
        content = msg.content or ""
        content = re.sub(r"```(?:json)?", "", content).strip().strip("`").strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            print(f"[LLM] no tool call, returning empty. Response: {content[:120]}")
            return {}

    def _final_clean(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normalise column names, clean coordinate columns, and enforce canonical column order. Drops all-null rows."""
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()

        cleaned_df = normalize_and_filter_columns(raw_df)
        cleaned_df = cleaned_df.replace(
            {"": None, "nan": None, "NaN": None, "None": None}
        )

        for col in ["Latitude", "Longitude"]:
            if col in cleaned_df.columns:
                cleaned_df[col] = cleaned_df[col].apply(
                    self._rapid_parser._clean_coordinate
                )

        ordered_cols = [col for col in EXPECTED_COLUMNS if col in cleaned_df.columns]
        cleaned_df = cleaned_df[ordered_cols]

        return cleaned_df.dropna(how="all").reset_index(drop=True)

    def _is_bad_output(self, df: pd.DataFrame) -> bool:
        """Return True if the OCR output is too poor to use without LLM repair.

        Checks (in order):
          - Empty or too few rows.
          - Latitude/Longitude fill rate below 80% (unparseable coordinates).
          - More than 15% of Mill Name values contain a token longer than 14
            characters — the threshold above which a token is likely a merged
            compound (e.g. "ADEIPLANTATIONAND" = 17 chars vs the longest real
            word "MANUFACTURING" = 13 chars).
          - Overall key-column fill rate below min_nonempty_ratio.
        """
        if df is None or df.empty:
            return True

        if len(df) < self.min_rows:
            return True

        key_cols = [
            col
            for col in ["Mill Name", "Country", "Latitude", "Longitude"]
            if col in df.columns
        ]

        if not key_cols:
            return True

        # Coordinates that couldn't be parsed (e.g. DMS format) become NaN after
        # _final_clean. Require at least 80% to be valid floats.
        for col in ["Latitude", "Longitude"]:
            if col in df.columns and df[col].notna().mean() < MIN_COORD_FILL_RATE:
                return True

        # Detect OCR-merged words: real individual words rarely exceed 14 chars
        # (e.g. "MANUFACTURING"=13). Tokens like "ADEIPLANTATIONAND" (17) signal
        # that adjacent words were fused. Flag if >15% of names have such tokens.
        # Threshold is 0.15 not 0.2: empirically 2019/2021 loreal sit at ~19%
        # and are clearly bad, while clean PDFs (e.g. 2022) are at 0%.
        if "Mill Name" in df.columns:
            names = df["Mill Name"].dropna().astype(str)
            has_fused = names.apply(
                lambda s: any(len(w) > MAX_FUSED_TOKEN_LENGTH for w in s.split())
            )
            if has_fused.mean() > MAX_FUSED_NAME_RATE:
                return True

        check_df = df[key_cols].replace("", pd.NA)
        return check_df.notna().mean().mean() < self.min_nonempty_ratio

    def _repair_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Send one chunk of OCR rows to the LLM for repair and return the result.

        Asks the model to fix merged words, normalise coordinates, and preserve
        every real mill row without inventing new ones.
        """
        detected_columns = chunk.columns.tolist()
        input_json = chunk.to_json(orient="records", force_ascii=False)

        prompt = f"""
        Repair this OCR-extracted palm oil mill table. The OCR often fuses adjacent words together without spaces.

        Return ONLY these exact columns (do not add any others):
        {detected_columns}

        Rules:
        - Do not invent rows. Preserve every real mill row from the input.
        - Fix merged words by restoring missing spaces (e.g. "KUALALUMPURKEPONG BERHAD" → "KUALA LUMPUR KEPONG BERHAD", "ABDIBUDIMULIA" → "ABDI BUDI MULIA").
        - Apply the same space-fixing to all text columns: Mill Name, Parent Company Name, Mill Company Name, Group Company Name, Province.
        - Missing fields must be null.
        - Convert comma decimals like "-1,96389" to "-1.96389".
        - Ignore empty rows and repeated header rows.

        Input records:
        {input_json}
        """

        response = self._completion(
            tools=[_make_repair_tool(detected_columns)],
            tool_choice="auto",
            messages=[{"role": "user", "content": prompt}],
        )

        args = self._tool_args(response)
        rows = args.get("rows", [])
        return pd.DataFrame(rows)

    def _llm_repair_dataframe(
        self, df: pd.DataFrame, chunk_size: int = 100
    ) -> pd.DataFrame:
        """Repair a full DataFrame by splitting it into chunks and calling _repair_chunk on each one.

        Chunking is necessary because returning all rows at once can exceed
        the model's output token limit (16,000 tokens ≈ 100–150 rows).
        """
        chunks = [df.iloc[i : i + chunk_size] for i in range(0, len(df), chunk_size)]
        repaired: list[pd.DataFrame] = []

        for i, chunk in enumerate(chunks):
            print(f"[LLM repair] chunk {i + 1}/{len(chunks)} ({len(chunk)} rows)")
            repaired.append(self._repair_chunk(chunk))

        if not repaired:
            return pd.DataFrame()
        return pd.concat(repaired, ignore_index=True)

    def _render_page_b64(self, page: fitz.Page) -> str:
        """Render a PDF page to a base64-encoded PNG at 2× scale."""
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        return base64.b64encode(pix.tobytes("png")).decode("utf-8")

    def _llm_extract_page(self, page: fitz.Page) -> list[dict]:
        """Send a single page image to the LLM and return extracted rows.

        Used when RapidOCR returns empty (e.g. scanned PDFs where pdfplumber
        cannot detect table structure).
        """
        image_b64 = self._render_page_b64(page)

        prompt = f"""
            This image contains a palm oil mill supplier table.

            Extract EVERY visible data row from the table. Do not skip any rows.

            The table may use any subset of these columns (map any variant spellings to the canonical name):
            {EXPECTED_COLUMNS}

            Common column name variants:
            - "State/Province", "State" → "Province"
            - "Company Name", "Mill Company" → "Mill Company Name"
            - "UML ID Number", "UML ID No" → "UML ID"
            - "Lat", "Latitude (Decimal Degree)" → "Latitude"
            - "Lon", "Lng", "Longitude (Decimal Degree)" → "Longitude"
            - "Parent Company" → "Parent Company Name"
            - "Group Company" → "Group Company Name"
            - "RSPO Certification" → "RSPO Status"

            Rules:
            - Do not return an empty list if table rows are visible.
            - Extract only data rows — ignore title text, footnotes, and page labels.
            - Use null for any field not present in the table.
            - Convert decimal commas to decimal points (e.g. "-1,96389" → -1.96389).
            - Convert DMS coordinates to decimal degrees (e.g. "2° 39' 5\"N" → 2.651389).
            - Latitude and Longitude must be numeric (N/E positive, S/W negative).
            - Do not invent rows that are not visible.
            """

        print(f"[LLM extract] sending page {page.number + 1}")

        response = self._completion(
            tools=[_make_extraction_tool()],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        args = self._tool_args(response)
        print("[LLM extract raw args]", args)

        rows = args.get("rows", [])
        print(f"[LLM extract] page {page.number + 1} rows returned: {len(rows)}")
        return rows

    def _llm_extract_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract rows from all relevant pages of a PDF using LLM vision.

        Pages are filtered by keyword heuristics: a page must contain "mill"
        and either have header keywords (any recognizable column header phrase) or
        follow a page that did. This seen_header flag handles continuation pages
        where column headers are not repeated.
        """
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        all_rows: list[dict] = []
        seen_header = False

        print(f"[LLM extract pdf] total pages: {len(doc)}")

        _HEADER_PHRASES = {
            "mill name",
            "latitude",
            "longitude",
            "uml id",
            "mill company",
        }

        for page in doc:
            text = page.get_text("text").lower()
            has_mill = "mill" in text
            has_header_keywords = any(phrase in text for phrase in _HEADER_PHRASES)

            if has_header_keywords:
                seen_header = True

            # After the header page, include all pages — mill names don't always
            # contain the word "mill" (e.g. Sime Darby "(SOU XX)" mills).
            keep = seen_header

            print(
                f"[page check] page={page.number + 1}, "
                f"mill={has_mill}, "
                f"country={'country' in text}, "
                f"latitude={'latitude' in text}, "
                f"longitude={'longitude' in text}, "
                f"keep={keep}"
            )

            if not keep:
                continue

            rows = self._llm_extract_page(page)
            all_rows.extend(rows)

        print(f"[LLM extract pdf] total rows returned: {len(all_rows)}")
        return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Main entry point: parse PDF bytes and return a structured DataFrame.

        Runs RapidOCR first. If the output is empty, falls back to LLM image
        extraction. If the output is messy (merged words, bad coordinates, low
        fill rate), falls back to LLM text repair. Otherwise returns the OCR
        output directly.
        """
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        print("[parse_pdf] running RapidOCR")
        rapid_raw = self._rapid_parser.parse_pdf(pdf_bytes)
        print(f"[parse_pdf] RapidOCR raw shape: {rapid_raw.shape}")

        rapid_df = self._final_clean(rapid_raw)
        print(f"[parse_pdf] RapidOCR cleaned shape: {rapid_df.shape}")

        if rapid_df.empty:
            print("[parse_pdf] RapidOCR empty → LLM image extraction")
            return self._final_clean(self._llm_extract_pdf(pdf_bytes))

        if not self._is_bad_output(rapid_df):
            print("[parse_pdf] RapidOCR output accepted")
            return rapid_df

        print("[parse_pdf] RapidOCR messy → LLM repair")
        return self._final_clean(self._llm_repair_dataframe(rapid_df))
