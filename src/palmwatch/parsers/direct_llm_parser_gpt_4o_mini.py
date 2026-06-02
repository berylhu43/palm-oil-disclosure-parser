"""Direct LLM text parser — PDF text → chunked LLM → structured rows.

Extracted from ``week_07.ipynb`` / ``week_08.ipynb`` notebook prototypes.
Uses OpenRouter via ``palmwatch.openrouter_chat`` (requires ``OPENROUTER_API_KEY``).
"""

from __future__ import annotations

import io
import json
import logging
import re
from typing import Any

import pandas as pd

from palmwatch.common import EXPECTED_COLUMNS, normalize_and_filter_columns
from palmwatch.openrouter_chat import chat_completion
from palmwatch.parser import Parser

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "We extract palm-oil mill supply tables from PDF text. "
    "Reply with STRICT JSON only — no prose, no markdown fences. "
    f"Each row must be an object whose keys are a subset of: {EXPECTED_COLUMNS}. "
    "Numeric Latitude / Longitude must be JSON numbers. "
    'Always return the shape: {"rows": [ {col: value, ...}, ... ]}. '
    'If you see no table rows, return {"rows": []}.'
)


def _pdfplumber_available() -> bool:
    try:
        import pdfplumber  # noqa: F401
    except BaseException:
        return False
    return True


def _pdf_pages_text(pdf_bytes: bytes) -> list[str]:
    """Return per-page text via pdfplumber, falling back to PyMuPDF."""
    if _pdfplumber_available():
        import pdfplumber

        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return pages

    import fitz

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return [page.get_text() or "" for page in doc]


def _pack_pages_into_chunks(pages: list[str], max_chars: int) -> list[str]:
    """Greedy pack pages into chunks <= max_chars; long pages get hard-split."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for page in pages:
        if not page:
            continue
        if len(page) > max_chars:
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_len = [], 0
            for i in range(0, len(page), max_chars):
                chunks.append(page[i : i + max_chars])
            continue
        if cur_len + len(page) + 2 > max_chars and cur:
            chunks.append("\n\n".join(cur))
            cur, cur_len = [], 0
        cur.append(page)
        cur_len += len(page) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def _parse_llm_json(reply: str) -> tuple[list[dict[str, Any]], str]:
    """Parse LLM JSON reply; salvage row dicts when the response truncates."""
    txt = (reply or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    if fenced:
        txt = fenced.group(1).strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError as exc:
        salvaged: list[dict[str, Any]] = []
        for mobj in re.finditer(r"\{[^{}]*\}", txt):
            try:
                obj = json.loads(mobj.group())
                if isinstance(obj, dict) and obj:
                    salvaged.append(obj)
            except json.JSONDecodeError:
                continue
        if salvaged:
            return salvaged, f"success_partial_json({len(salvaged)})"
        return [], f"json_error: {exc}"

    rows = data.get("rows") if isinstance(data, dict) else data
    if rows is None and isinstance(data, dict) and "headers" in data:
        return [], "headers_only"
    if not isinstance(rows, list):
        return [], "no_rows_field"
    return [r for r in rows if isinstance(r, dict)], "success"


class DirectLLMParser(Parser):
    """Send extracted PDF text to an LLM and parse JSON table rows.

    Long PDFs are split into page-based text chunks (default 8000 chars,
    max 6 chunks) so the model sees the full document without truncating
    the first pages only.  Requires ``OPENROUTER_API_KEY`` in the environment.
    """

    def __init__(
        self,
        model: str = "openrouter/openai/gpt-4o-mini",
        max_chars_per_chunk: int = 8000,
        max_chunks_per_pdf: int = 6,
        max_pages: int | None = None,
        max_tokens: int = 4000,
    ) -> None:
        """Configure OpenRouter model and chunking limits."""
        self.model = model
        self.max_chars_per_chunk = max_chars_per_chunk
        self.max_chunks_per_pdf = max_chunks_per_pdf
        self.max_pages = max_pages
        self.max_tokens = max_tokens
        self.last_status: str = ""
        self.last_chunk_count: int = 0

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract mill-supplier rows from PDF text via chunked LLM calls."""
        pages = _pdf_pages_text(pdf_bytes)
        if self.max_pages is not None:
            pages = pages[: self.max_pages]
        if not any(p.strip() for p in pages):
            self.last_status = "empty_text"
            self.last_chunk_count = 0
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        chunks = _pack_pages_into_chunks(pages, self.max_chars_per_chunk)[
            : self.max_chunks_per_pdf
        ]
        self.last_chunk_count = len(chunks)

        all_rows: list[dict[str, Any]] = []
        statuses: list[str] = []

        for ci, chunk in enumerate(chunks, 1):
            user_prompt = (
                f"PDF chunk {ci}/{len(chunks)}. "
                "Extract every supplier/mill row visible in this chunk. "
                "Use the column names from the table headers when possible; "
                "omit keys you don't see.\n\n"
                f"--- PDF TEXT START ---\n{chunk}\n--- PDF TEXT END ---"
            )
            try:
                reply = chat_completion(
                    [
                        {"role": "system", "content": _DEFAULT_SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=self.model,
                    completion_kwargs={
                        "temperature": 0,
                        "max_tokens": self.max_tokens,
                        "response_format": {"type": "json_object"},
                    },
                )
            except KeyboardInterrupt:
                raise
            except BaseException as exc:
                logger.warning("DirectLLM chunk %d failed: %s", ci, exc)
                statuses.append(f"chunk_{ci}_api_error:{type(exc).__name__}")
                continue

            rows, chunk_status = _parse_llm_json(reply)
            statuses.append(f"chunk_{ci}:{chunk_status}({len(rows)})")
            all_rows.extend(rows)

        if all_rows:
            self.last_status = "success"
            return normalize_and_filter_columns(pd.DataFrame(all_rows))

        self.last_status = (
            "no_rows | " + " | ".join(statuses) if statuses else "no_rows"
        )
        return pd.DataFrame(columns=EXPECTED_COLUMNS)
