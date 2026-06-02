"""Parser combining PyMuPDF extraction with an LLM correction pass."""

import base64
import json
import re

import fitz
import pandas as pd
from litellm import completion

from palmwatch.common import EXPECTED_COLUMNS
from palmwatch.parser import Parser
from palmwatch.settings import DATA_DIR

# Tool: column-level correction when PyMuPDF data is valid
_CORRECTION_TOOL = {
    "type": "function",
    "function": {
        "name": "correct_table",
        "description": (
            "Submit the column transformation spec that corrects the raw PyMuPDF extraction "
            "to match the standard schema."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skip_first_n_rows": {
                    "type": "integer",
                    "description": (
                        "Number of rows at the start of the data (after the first header row) "
                        "to skip. Use this when PyMuPDF includes extra header rows or blank "
                        "separator rows as data rows — e.g. a multi-row header. Set to 0 if none."
                    ),
                },
                "column_transformations": {
                    "type": "array",
                    "description": "One entry per raw extracted column.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "raw_column": {
                                "type": "string",
                                "description": "Exact raw column name as extracted by PyMuPDF.",
                            },
                            "action": {
                                "type": "string",
                                "enum": ["rename", "split", "drop"],
                                "description": (
                                    "rename: map to a standard column name. "
                                    "split: column contains data from two merged columns — "
                                    "provide targets and split_separator. "
                                    "drop: remove this column entirely."
                                ),
                            },
                            "target": {
                                "type": "string",
                                "description": "For action=rename: the standard column name.",
                            },
                            "targets": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "For action=split: exactly two standard column names "
                                    "[first_part, second_part]."
                                ),
                            },
                            "split_separator": {
                                "type": "string",
                                "description": (
                                    "For action=split: the separator string or regex pattern "
                                    "used to split the merged cell value."
                                ),
                            },
                        },
                        "required": ["raw_column", "action"],
                    },
                },
                "continuation_anchor_column": {
                    "type": "string",
                    "description": (
                        "Raw column name (exact, as it appears in the header) that identifies "
                        "whether a row is a continuation (overflow) row caused by PyMuPDF "
                        "splitting a multi-line cell across rows. "
                        "Use the column that is ALWAYS non-empty in a real record row and "
                        "ALWAYS empty in a continuation row. "
                        "Prefer Mill Name as the anchor — every record has one and it is the "
                        "primary identifier. Fall back to Parent Company Name if Mill Name "
                        "itself wraps. Set to null/omit if no row splitting is detected."
                    ),
                },
                "continuation_merge_direction": {
                    "type": "string",
                    "enum": ["up", "down"],
                    "description": (
                        "Which direction to merge continuation rows relative to the main record row. "
                        "Examine the sample rows carefully: "
                        "'up' — the continuation row appears AFTER the main row (anchor is empty "
                        "in the row below a real record, e.g. Mill Name is in the top row and the "
                        "overflow Country text appears in the next row with no Mill Name). "
                        "'down' — the continuation row appears BEFORE the main row (anchor is empty "
                        "in the row above a real record, e.g. an overflow Country line appears first "
                        "and the Mill Name row comes after). "
                        "Only set this when continuation_anchor_column is also set."
                    ),
                },
            },
            "required": ["skip_first_n_rows", "column_transformations"],
        },
    },
}

# Tool: full row extraction when PyMuPDF cell values are null
_EXTRACTION_TOOL = {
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
                        "type": "array",
                        "description": "Cell values in the same column order as provided.",
                        "items": {"type": "string"},
                    },
                }
            },
            "required": ["rows"],
        },
    },
}

_EXPECTED_COLS_BULLET = "\n".join(f"  - {c}" for c in EXPECTED_COLUMNS)


class PyMuPDFLLMParser(Parser):
    """PyMuPDF parser with a Claude LLM second-pass correction using a reference page image.

    Normal path: PyMuPDF extracts valid cell data → LLM corrects column names / splits
    merged columns via a structured transformation spec.

    Fallback path: PyMuPDF detects table structure but returns null cell values (happens
    with some PDFs) → LLM extracts row data directly from each page image.

    Column matching is intentionally left to the LLM: PyMuPDF sometimes extracts data rows
    with a different column count than the header, so no column-to-header alignment is done
    during extraction.
    """

    def __init__(
        self,
        snap_x_tolerance: int = 3,
        snap_y_tolerance: int = 3,
        model: str = "openrouter/openai/gpt-4o-mini",
        sample_rows: int = 15,
        provider_order: list[str] | None = None,
    ) -> None:
        """Initialize the PyMuPDFLLMParser with extraction and model settings.

        Args:
            snap_x_tolerance: Horizontal snap tolerance for PyMuPDF find_tables.
            snap_y_tolerance: Vertical snap tolerance for PyMuPDF find_tables.
            model: LiteLLM model string for the LLM correction pass.
            sample_rows: Number of data rows to include in the LLM correction prompt.
            provider_order: Preferred provider order for OpenRouter routing.
        """
        self.snap_x_tolerance = snap_x_tolerance
        self.snap_y_tolerance = snap_y_tolerance
        self.model = model
        self.sample_rows = sample_rows
        self.provider_order = provider_order or [
            "DeepInfra",
            "NovitaAI",
            "Chutes",
            "Parasail",
        ]
        pdf_col_map_raw = json.loads((DATA_DIR / "pdf_column_map.json").read_text())
        self._pdf_column_map = {
            k: v for k, v in pdf_col_map_raw.items() if not k.startswith("_")
        }
        self.token_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    @staticmethod
    def _normalize_header(name: str) -> str:
        return re.sub(r"\s+", " ", name.replace("\n", " ")).strip()

    def _find_header_row_idx(self, extracted: list[list]) -> int:
        """Return the index of the row that best matches known column-map keys.

        Scans the first 10 rows and returns the index with the most matches
        against self._pdf_column_map (minimum 2 matches required).  Returns 0
        when no clear header row is found so the first row is used as-is.
        """
        best_idx = 0
        best_score = 0
        min_catch = 2
        for i, row in enumerate(extracted[:10]):
            score = sum(
                1
                for cell in row
                if cell and self._normalize_header(str(cell)) in self._pdf_column_map
            )
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx if best_score >= min_catch else 0

    # ------------------------------------------------------------------
    # Step 1: PyMuPDF extraction — raw rows, no column matching
    # ------------------------------------------------------------------

    @staticmethod
    def _has_content_overflow(page: fitz.Page) -> bool:
        """Return True when drawing content extends beyond the page MediaBox.

        Some PDFs draw table borders in user-space coordinates that exceed the
        MediaBox dimensions. find_tables compresses those coordinates into device
        space, collapsing row heights below snap_y tolerance so all rows merge.
        Pages flagged here must use text-based extraction instead of find_tables.
        """
        drawings = page.get_drawings()
        if not drawings:
            return False
        max_y = max(p["rect"].y1 for p in drawings)
        max_x = max(p["rect"].x1 for p in drawings)
        return max_y > page.rect.height or max_x > page.rect.width

    @staticmethod
    @staticmethod
    def _extract_block_records(page: fitz.Page) -> list[list]:
        """Extract records from PDFs where each text block is a narrow vertical strip containing all values of one record as newline-separated text.

        Some PDFs store each table record as a thin column of text spanning most of the
        page height (transposed layout). This method detects that format and reconstructs
        the rows. If the widest block contains 2 times the normal number of lines, its first
        half is treated as a header row.
        """
        min_block = 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        if not blocks:
            return []

        page_height = page.rect.height
        narrow_blocks = [
            b
            for b in blocks
            if (b[2] - b[0]) < page.rect.width / 20
            and (b[3] - b[1]) > page_height * 0.3
        ]
        if len(narrow_blocks) < min_block:
            return []

        narrow_blocks.sort(key=lambda b: b[0])

        block_lines = [
            [ln.replace("\xa0", " ").strip() for ln in b[4].split("\n") if ln.strip()]
            for b in narrow_blocks
        ]

        counts = [len(lines) for lines in block_lines]
        record_size = max(set(counts), key=counts.count)
        if record_size < 1:
            return []

        rows: list[list] = []
        for lines in block_lines:
            if len(lines) == record_size * 2:
                rows.append(lines[:record_size])  # header
                rows.append(lines[record_size:])  # first data record
            elif len(lines) >= record_size:
                rows.append(lines[:record_size])
        return rows

    @staticmethod
    def _get_col_boundaries(page: fitz.Page, snap_x: float) -> list[float]:
        """Derive column x-boundaries from vertical border lines on the page.

        Vertical line x-positions share the same coordinate space as text words
        even when horizontal lines overflow the MediaBox, so they are reliable
        column separators for text-based extraction.
        """
        v_lines = [p for p in page.get_drawings() if p["rect"].width < snap_x * 2 + 2]
        if not v_lines:
            return []
        x_positions = sorted(p["rect"].x0 for p in v_lines)
        boundaries: list[float] = []
        for x in x_positions:
            if not boundaries or x - boundaries[-1] > snap_x:
                boundaries.append(x)
        return boundaries

    @staticmethod
    def _colored_bg_rects(page: fitz.Page) -> list[fitz.Rect]:
        """Return bounding rects of the header band only.

        Colors whose rects span a small y-range (≤ 20% of page height) are
        header-band fills — they appear once or a few times at the top.
        Colors that repeat throughout the page (large y-range) are alternating
        data-row stripe backgrounds and are excluded so their text is preserved.
        When a PDF has both a section-title row and a column-header row (each a
        different color, both at the top), both are included so non-black text on
        either row is accepted by _extract_spans_based.
        """
        min_color_rec = 0.9
        non_white = []
        for d in page.get_drawings():
            fill = d.get("fill")
            if fill is None:
                continue
            # Scalar 1 = white (grayscale); tuple near (1,1,1) = white RGB — skip both
            if fill == 1:
                continue
            if isinstance(fill, tuple | list) and all(
                c > min_color_rec for c in fill[:3]
            ):
                continue
            non_white.append(d)

        if not non_white:
            return []

        def _color_key(d: dict) -> tuple | float | None:
            fill = d.get("fill")
            if isinstance(fill, (tuple | list)):
                return tuple(round(c, 1) for c in fill[:3])
            return fill

        # Compute y-range (min-y to max-y) for each distinct fill color.
        page_height = page.rect.height
        color_y: dict = {}
        for d in non_white:
            key = _color_key(d)
            y0, y1 = d["rect"][1], d["rect"][3]
            if key not in color_y:
                color_y[key] = [y0, y1]
            else:
                if y0 < color_y[key][0]:
                    color_y[key][0] = y0
                if y1 > color_y[key][1]:
                    color_y[key][1] = y1

        # Header-band colors span a small vertical range; stripe colors span the page.
        threshold = 0.20 * page_height
        header_colors = {
            color
            for color, (y_min, y_max) in color_y.items()
            if (y_max - y_min) <= threshold
        }

        if not header_colors:
            # All colors repeat throughout the page. Fall back to the topmost one.
            non_white.sort(key=lambda d: d["rect"][1])
            header_colors = {_color_key(non_white[0])}

        return [
            fitz.Rect(d["rect"]) for d in non_white if _color_key(d) in header_colors
        ]

    @staticmethod
    def _black_words(page: fitz.Page) -> list[tuple]:
        """Return (x0, y0, x1, y1, text) word tuples from black (color=0) spans only.

        Uses rawdict so each character has its own bbox, giving accurate per-word
        positions even when colored watermark spans overlap with black text spans.
        """
        result = []
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("color", 0) != 0:
                        continue
                    word_chars: list = []
                    for char in span.get("chars", []):
                        if char["c"].strip():
                            word_chars.append(char)
                        elif word_chars:
                            x0 = min(c["bbox"][0] for c in word_chars)
                            y0 = min(c["bbox"][1] for c in word_chars)
                            x1 = max(c["bbox"][2] for c in word_chars)
                            y1 = max(c["bbox"][3] for c in word_chars)
                            result.append(
                                (x0, y0, x1, y1, "".join(c["c"] for c in word_chars))
                            )
                            word_chars = []
                    if word_chars:
                        x0 = min(c["bbox"][0] for c in word_chars)
                        y0 = min(c["bbox"][1] for c in word_chars)
                        x1 = max(c["bbox"][2] for c in word_chars)
                        y1 = max(c["bbox"][3] for c in word_chars)
                        result.append(
                            (x0, y0, x1, y1, "".join(c["c"] for c in word_chars))
                        )
        return result

    @staticmethod
    def _extract_table_black_only(
        page: fitz.Page, table: fitz.table.Table
    ) -> list[list]:
        """Re-implement table.extract() keeping only black (color=0) text per cell."""
        result = []
        for row in table.rows:
            row_data = []
            for cell_bbox in row.cells:
                if cell_bbox is None:
                    row_data.append(None)
                    continue
                d = page.get_text("dict", clip=fitz.Rect(cell_bbox))
                parts = []
                for block in d["blocks"]:
                    for line in block.get("lines", []):
                        line_text = " ".join(
                            span["text"]
                            for span in line.get("spans", [])
                            if span.get("color", 0) == 0
                        ).strip()
                        if line_text:
                            parts.append(line_text)
                row_data.append("\n".join(parts) if parts else None)
            result.append(row_data)
        return result

    def _extract_text_based(self, page: fitz.Page, y_min: float = 0.0) -> list[list]:
        """Reconstruct table rows from word positions when find_tables cannot build a correct grid.

        Due to a coordinate-space mismatch between border lines and text content.

        y_min: ignore words whose top edge is above this y-coordinate. Used for
        borderless tables where find_tables already captured the header row so we
        only want text below the header band.
        """
        min_bound = 2
        header_max = 50
        header_min = 3
        min_yz = 20
        words = self._black_words(page)
        if y_min > 0:
            words = [w for w in words if w[1] >= y_min]

        # Exclude words that sit on a colored background rectangle (e.g. a header
        # band with yellow/blue fill). This catches header rows whose text happens
        # to be pure black so _black_words would otherwise pass them through.
        # Only apply when y_min > 0 (data-only extraction — the header is already
        # excluded by position).  When y_min=0 we need the header words so that
        # _find_header_row_idx can locate the real header row.
        colored_rects = self._colored_bg_rects(page)
        if colored_rects and y_min > 0:

            def _on_colored_bg(w: tuple) -> bool:
                for r in colored_rects:
                    if w[0] < r.x1 and w[2] > r.x0 and w[1] < r.y1 and w[3] > r.y0:
                        return True
                return False

            words = [w for w in words if not _on_colored_bg(w)]

        if not words:
            return []

        col_boundaries = self._get_col_boundaries(page, self.snap_x_tolerance)
        if len(col_boundaries) < min_bound:
            return []

        # Use horizontal border lines as row boundaries when they are dense
        # enough to be row separators (e.g. multi-tier tables with 300+ rows
        # per page where rows are only 1–2 px apart).  Otherwise fall back to
        # y-midpoint proximity grouping with a fixed tolerance.
        horiz_ys = sorted(
            d["rect"][1]
            for d in page.get_drawings()
            if (d["rect"][2] - d["rect"][0]) > header_max
            and (d["rect"][3] - d["rect"][1]) < header_min
            and d["rect"][1] >= y_min
        )
        rows: list[tuple[float, list[tuple[float, str]]]] = []
        if len(horiz_ys) >= min_yz:
            # Build a bucket per inter-line gap; key = index of the lower line.
            buckets: dict[int, list[tuple[float, str]]] = {}
            for w in words:
                x0, y0, y1, text = w[0], w[1], w[2], w[4]
                ym = (y0 + y1) / 2
                idx = sum(1 for y in horiz_ys if y < ym)
                buckets.setdefault(idx, []).append((x0, text))
            rows = [
                (horiz_ys[i] if i < len(horiz_ys) else horiz_ys[-1], words)
                for i, words in sorted(buckets.items())
            ]
        else:
            row_tolerance = 3.0
            for w in words:
                x0, y0, y1, text = w[0], w[1], w[2], w[4]
                ym = (y0 + y1) / 2
                matched = next(
                    (
                        i
                        for i, (ry, _) in enumerate(rows)
                        if abs(ym - ry) <= row_tolerance
                    ),
                    None,
                )
                if matched is None:
                    rows.append((ym, [(x0, text)]))
                else:
                    rows[matched][1].append((x0, text))
            rows.sort(key=lambda r: r[0])

        # Assign words to columns by x-midpoint.
        n_cols = len(col_boundaries) - 1
        table: list[list] = []
        for _ry, row_words in rows:
            row_words.sort(key=lambda w: w[0])
            row: list[str] = [""] * n_cols
            for xw, text in row_words:
                for ci in range(n_cols):
                    left = col_boundaries[ci]
                    right = (
                        col_boundaries[ci + 1]
                        if ci + 1 < len(col_boundaries)
                        else float("inf")
                    )
                    if left <= xw < right:
                        row[ci] = (row[ci] + " " + text).strip()
                        break
            table.append(row)

        return table

    @staticmethod
    def _extract_spans_based(page: fitz.Page, y_min: float = 0.0) -> list[list]:
        """Extract table rows from text spans for borderless PDFs with no drawn lines.

        Groups black (color=0) text spans by y-position into rows and sorts by
        x-position within each row.  Unlike _extract_text_based, this requires no
        vertical border lines for column detection.

        Uses _colored_bg_rects to separate header from data: spans that fall on the
        first (topmost) colored background are placed first as header rows; all other
        spans (white or alternating data-row backgrounds) follow as data rows.  When
        no colored backgrounds exist all spans are returned in y-order and the header
        is identified later by _find_header_row_idx via column-name matching.
        """
        row_tolerance = 3.0
        colored_rects = PyMuPDFLLMParser._colored_bg_rects(page)

        def _on_header_bg(x0: float, y0: float, x1: float, y1: float) -> bool:
            for r in colored_rects:
                if x0 < r.x1 and x1 > r.x0 and y0 < r.y1 and y1 > r.y0:
                    return True
            return False

        header_rows: list[tuple[float, list[tuple[float, str]]]] = []
        data_rows: list[tuple[float, list[tuple[float, str]]]] = []

        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    chars = span.get("chars", [])
                    if not chars:
                        continue
                    text = "".join(c["c"] for c in chars).strip()
                    if not text:
                        continue
                    x0 = min(c["bbox"][0] for c in chars)
                    y0 = min(c["bbox"][1] for c in chars)
                    x1 = max(c["bbox"][2] for c in chars)
                    y1 = max(c["bbox"][3] for c in chars)
                    ym = (y0 + y1) / 2
                    if ym < y_min:
                        continue
                    on_header = colored_rects and _on_header_bg(x0, y0, x1, y1)
                    # For data spans keep only black (color=0) text to avoid watermarks.
                    # For header-band spans accept any color — header text is often white.
                    if not on_header and span.get("color", 0) != 0:
                        continue
                    target = header_rows if on_header else data_rows
                    matched = next(
                        (
                            i
                            for i, (ry, _) in enumerate(target)
                            if abs(ym - ry) <= row_tolerance
                        ),
                        None,
                    )
                    if matched is None:
                        target.append((ym, [(x0, text)]))
                    else:
                        target[matched][1].append((x0, text))

        def _to_rows(bucket: list[tuple[float, list[tuple[float, str]]]]) -> list[list]:
            bucket.sort(key=lambda r: r[0])
            return [
                [text for _, text in sorted(row_words, key=lambda w: w[0])]
                for _, row_words in bucket
            ]

        return _to_rows(header_rows) + _to_rows(data_rows)

    def _adaptive_snap(
        self,
        doc: fitz.Document,
        default_x: float,
        default_y: float,
    ) -> tuple[float, float]:
        """Scan the first table to detect border-artifact columns and rows.

        Artifact lines from PDF cell borders are only a few pixels wide/tall.
        Setting snap tolerances just above the widest/tallest artifact causes
        PyMuPDF to merge them during find_tables(), fixing spurious columns/rows
        and downstream row-alignment issues.
        Returns (snap_x, snap_y), falling back to defaults if no artifacts found.
        Overflow pages are skipped because find_tables produces unusable output on them.
        Row heights are computed from data rows only (after the detected header row)
        so that title or merged-header rows with unusual heights do not skew the
        artifact classification.

        The artifact/real split uses the largest gap in the sorted height distribution
        rather than a fixed threshold, so compact PDFs (row height < 10 pt) are handled
        correctly alongside standard ones.
        """

        def _gap_split(values: list[float], default: float) -> float:
            """Return snap = max_artifact + 1 using largest-gap detection, or default.

            Three guards prevent false positives when there are no artifacts:
            1. The largest gap must be > 1 pt (meaningful separation).
            2. It must be at least 3× the next largest gap (dominant bimodal split,
               not just natural variation in a unimodal distribution).
            3. The lower cluster must contain only narrow values (< 5 pt) — true
               border-line artifacts, not real columns that happen to be narrower.
            """
            min_raw_row = 5
            unique_row = 2
            unique = sorted({round(v, 1) for v in values})
            if len(unique) < unique_row:
                return default
            gaps = [unique[i + 1] - unique[i] for i in range(len(unique) - 1)]
            max_gap = max(gaps)
            if max_gap <= 1.0:
                return default
            # The gap must dominate all others; natural column-width variation
            # produces gaps of similar size that should not trigger a split.
            other_gaps = [g for g in gaps if g != max_gap]
            if other_gaps and max_gap <= 3 * max(other_gaps):
                return default
            split_idx = gaps.index(max_gap)
            artifact_cluster = [v for v in values if v <= unique[split_idx]]
            real_cluster = [v for v in values if v > unique[split_idx]]
            if not artifact_cluster or not real_cluster:
                return default
            # The lower cluster must be narrow enough to be border-line artifacts.
            if max(artifact_cluster) > min_raw_row:
                return default
            return max(artifact_cluster) + 1.0

        for i in range(len(doc)):
            page = doc[i]
            if PyMuPDFLLMParser._has_content_overflow(page):
                continue
            tables = page.find_tables(
                snap_x_tolerance=default_x,
                snap_y_tolerance=default_y,
            ).tables
            for table in tables:
                if not table.rows:
                    continue
                extracted = table.extract()
                if not extracted:
                    continue
                header_idx = self._find_header_row_idx(extracted)
                col_widths = [
                    cell[2] - cell[0]
                    for cell in table.rows[0].cells
                    if cell is not None
                ]
                # Use only data rows (below the header) for height computation
                # so that tall title rows or short header rows don't pollute
                # the artifact/real classification.
                data_rows = table.rows[header_idx + 1 :]
                if not data_rows:
                    return default_x, default_y
                row_heights = [
                    cell[3] - cell[1]
                    for row in data_rows
                    for cell in row.cells[:1]
                    if cell is not None
                ]
                snap_x = _gap_split(col_widths, default_x)
                snap_y = _gap_split(row_heights, default_y)
                return snap_x, snap_y
        return default_x, default_y

    def _extract_raw(self, doc: fitz.Document) -> tuple[list[list], int, bool]:
        """Extract all table rows as raw lists.

        Returns (all_rows, first_table_page_index, used_borderless_fallback).
        The first element of all_rows is the header row. No column-to-header alignment
        is performed so row length mismatches do not cause errors.
        snap tolerances are determined adaptively before extraction begins.
        Pages with content overflow use text-based extraction; others use find_tables.
        used_borderless_fallback is True when find_tables returned only a header row and
        text-based extraction was used for the data — in that case rows are already
        complete records and should not be merged by _merge_by_anchor.
        """
        snap_x, snap_y = self._adaptive_snap(
            doc, default_x=self.snap_x_tolerance, default_y=self.snap_y_tolerance
        )

        min_raw_row = 5
        max_row = 7
        all_rows: list[list] = []
        first_table_page = 0
        found_first = False
        used_borderless_fallback = False

        for i, page in enumerate(doc):
            raw_from_tables = False
            if self._has_content_overflow(page):
                # Try find_tables first — it works correctly on some overflow PDFs
                # (e.g. horizontal borders overflow but row structure is intact).
                # If the result is collapsed (many newlines jammed into single cells),
                # attempt text/spans-based extraction for the data rows instead.
                # If that also fails, keep only a cleaned header row so
                # _is_mostly_null triggers the LLM image-extraction fallback.
                tables = page.find_tables(
                    snap_x_tolerance=snap_x,
                    snap_y_tolerance=snap_y,
                ).tables
                raw = None
                for table in tables:
                    extracted = table.extract()
                    if not extracted:
                        continue
                    max_nl = max(
                        (c.count("\n") for row in extracted for c in row if c),
                        default=0,
                    )
                    if max_nl > max_row:
                        # Collapsed: rows merged into giant multi-line cells.
                        # Salvage clean column names from the first line of each
                        # header cell, then attempt text/spans-based extraction
                        # for the actual data rows on this page.
                        # The salvaged header is prepended so that header
                        # detection and column mapping work on the first page
                        # and the header row is recognised and skipped on
                        # subsequent pages.  If both fallbacks fail, the
                        # single-row raw triggers the LLM image-extraction
                        # path downstream.
                        salvaged_header = [
                            c.split("\n")[0].strip() if c else None
                            for c in extracted[0]
                        ]
                        fallback = self._extract_text_based(page)
                        fallback_borderless = False
                        if not fallback:
                            fallback = self._extract_spans_based(page)
                            fallback_borderless = bool(fallback)
                        if fallback:
                            raw = [salvaged_header] + fallback
                            if fallback_borderless:
                                used_borderless_fallback = True
                        else:
                            raw = [salvaged_header]
                    elif len(extracted) <= min_raw_row:
                        # Too few rows — likely a title/cover page, not real
                        # table data.  Fall through to _extract_block_records so
                        # transposed-layout PDFs (e.g. Nestle 2023) are handled
                        # correctly instead of picking up a stray header row.
                        pass
                    else:
                        raw = [
                            [
                                v.replace("\n", " ").strip()
                                if isinstance(v, str)
                                else v
                                for v in row
                            ]
                            for row in extracted
                        ]
                        raw_from_tables = True
                    break
                if not raw:
                    raw = self._extract_block_records(page)
                    if raw:
                        used_borderless_fallback = True
                    else:
                        raw = self._extract_text_based(page)
                        if not raw:
                            raw = self._extract_spans_based(page)
                            if raw:
                                used_borderless_fallback = True
                        # _extract_text_based succeeded: bordered table — keep
                        # skip_n and allow_merge from LLM (do not set flag).
                        if not raw:
                            continue
            else:
                tables = page.find_tables(
                    snap_x_tolerance=snap_x,
                    snap_y_tolerance=snap_y,
                ).tables
                raw = None
                raw_from_tables = False
                selected_table = None
                for table in tables:
                    extracted = table.extract()
                    if not extracted:
                        continue
                    max_nl = max(
                        (c.count("\n") for row in extracted for c in row if c),
                        default=0,
                    )
                    if max_nl > max_row:
                        # Collapsed: find_tables merged all rows into a few
                        # giant multi-line cells (e.g. dense multi-tier tables).
                        # Fall through to _extract_text_based which uses
                        # vertical border lines for column detection instead.
                        break
                    raw = [
                        [
                            v.replace("\n", " ").strip() if isinstance(v, str) else v
                            for v in row
                        ]
                        for row in extracted
                    ]
                    raw_from_tables = True
                    selected_table = table
                    break
                if not raw:
                    block_raw = self._extract_block_records(page)
                    if block_raw:
                        raw = block_raw
                        used_borderless_fallback = True
                    else:
                        text_raw = self._extract_text_based(page)
                        if text_raw:
                            raw = text_raw
                            # Bordered table — column lines exist, just find_tables
                            # failed.  LLM skip_n / allow_merge still apply.
                        else:
                            spans_raw = self._extract_spans_based(page)
                            if spans_raw:
                                raw = spans_raw
                                used_borderless_fallback = True
                            else:
                                continue

                # Borderless/header-only tables: find_tables captures only header
                # row(s) but not the data rows.  Use text-based extraction for the
                # data.
                if len(raw) == 1 and selected_table is not None:
                    # Truly borderless: single header row.  On the first page, clip
                    # below the header row to exclude title/logo text.  On subsequent
                    # pages use y_min=0 to capture data rows that overflowed from the
                    # previous page's company group.
                    header_bottom_y = selected_table.bbox[3]
                    y_min = header_bottom_y if not found_first else 0.0
                    text_raw = self._extract_text_based(page, y_min=y_min)
                    # Discard if every extracted row is empty (column detection failed)
                    if text_raw and not any(
                        any(c and str(c).strip() for c in row) for row in text_raw
                    ):
                        text_raw = []
                    if text_raw:
                        raw = raw + text_raw
                        used_borderless_fallback = True
                    else:
                        spans_raw = self._extract_spans_based(page, y_min=y_min)
                        if spans_raw:
                            raw = raw + spans_raw
                            used_borderless_fallback = True
                        else:
                            block_raw = self._extract_block_records(page)
                            if block_raw:
                                raw = block_raw  # already includes proper header
                                used_borderless_fallback = True
                elif 1 < len(raw) <= min_raw_row and selected_table is not None:
                    # find_tables found a few rows but they are all header rows
                    # (e.g. JJ: section-title row + column-header row).  The actual
                    # data rows sit below the table header section.  Always clip at
                    # the table bbox bottom so page titles above are excluded.
                    header_bottom_y = selected_table.bbox[3]
                    text_raw = self._extract_text_based(page, y_min=header_bottom_y)
                    if text_raw and not any(
                        any(c and str(c).strip() for c in row) for row in text_raw
                    ):
                        text_raw = []
                    if text_raw and len(text_raw) > len(raw):
                        if not found_first:
                            # Keep find_tables rows so _find_header_row_idx can
                            # locate the real column header row among them.
                            raw = raw + text_raw
                        else:
                            # On subsequent pages only data rows are needed.
                            raw = text_raw
                        # Column boundary lines exist — not borderless; leave
                        # used_borderless_fallback unchanged.

            if not found_first:
                # Discard pre-header rows (e.g. title/description rows that
                # find_tables merges into the table as the first row).
                header_idx = self._find_header_row_idx(raw)
                # Skip fallback-only pages (cover pages, title pages) that have
                # no recognisable column names — their text is garbage and would
                # corrupt the header.  find_tables rows are always trusted.
                if not raw_from_tables and header_idx == 0:
                    score = sum(
                        1
                        for cell in (raw[0] if raw else [])
                        if cell
                        and self._normalize_header(str(cell)) in self._pdf_column_map
                    )
                    if score == 0:
                        # Undo any borderless flag set by this skipped page.
                        used_borderless_fallback = False
                        continue
                if header_idx > 0:
                    raw = raw[header_idx:]
                all_rows.extend(raw)
                first_table_page = i
                found_first = True
            else:
                header = all_rows[0] if all_rows else None
                n_header = len(header) if header else 0

                # Detect structural None columns: some pages repeat a header with
                # extra None-only spacer columns (e.g. 7-col layout for a 5-col table).
                # If the page's first row is wider than the main header but has exactly
                # n_header non-None/non-empty values, treat those positions as the
                # column map and skip the page-level header row.
                page_row0 = raw[0] if raw else None
                keep_positions: list[int] | None = None
                data_start = 0

                if (
                    page_row0 is not None
                    and page_row0 != header
                    and n_header
                    and len(page_row0) > n_header
                ):
                    non_empty = [
                        i
                        for i, v in enumerate(page_row0)
                        if not (v is None or (isinstance(v, str) and not v.strip()))
                    ]
                    if len(non_empty) == n_header:
                        keep_positions = non_empty
                        data_start = 1  # page_row0 was a structural header; skip it

                for row in raw[data_start:]:
                    if row == header:
                        continue
                    if keep_positions is not None and len(row) > n_header:
                        row = [row[i] if i < len(row) else None for i in keep_positions]
                    all_rows.append(row)

        return all_rows, first_table_page, used_borderless_fallback

    @staticmethod
    def _deduplicate_headers(headers: list) -> list[str]:
        """Give every header a unique name so no two columns collide in the lookup.

        Blank or None headers become 'col_<i>'. Duplicate names get '_<i>' appended.
        """
        seen: dict[str, int] = {}
        result = []
        for i, h in enumerate(headers):
            name = str(h).strip() if h else f"col_{i}"
            if not name:
                name = f"col_{i}"
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 0
            result.append(name)
        return result

    @staticmethod
    def _realign_shifted_rows(headers: list[str], data_rows: list[list]) -> list[list]:
        """Re-align rows where find_tables places data one position before the named header column.

        Detected when row[first_named - 1] is non-empty and row[first_named] is empty.
        Each named column's value is moved from pos-1 to pos only when pos-1 is occupied
        and pos is empty, so columns already at the correct position are left untouched.
        """
        n = len(headers)
        named_positions = [
            i for i, h in enumerate(headers) if h and not h.startswith("col_")
        ]
        if not named_positions or named_positions[0] == 0:
            return data_rows

        first_named = named_positions[0]
        result = []
        for row in data_rows:
            if len(row) != n:
                result.append(row)
                continue
            val_before = row[first_named - 1]
            val_at = row[first_named]
            is_shifted = (val_before and str(val_before).strip()) and (
                not val_at or not str(val_at).strip()
            )
            if not is_shifted:
                result.append(row)
                continue
            row = list(row)
            for p in named_positions:
                if p == 0:
                    continue
                prev = p - 1
                if (row[prev] and str(row[prev]).strip()) and (
                    not row[p] or not str(row[p]).strip()
                ):
                    row[p] = row[prev]
                    row[prev] = None
            result.append(row)
        return result

    @staticmethod
    def _normalize_doubled_headers(
        headers: list[str], data_rows: list[list]
    ) -> tuple[list[str], list[list]]:
        """Collapse doubled column patterns (e.g. UML ID / UML ID_1 alternating) into single cols.

        Some PDFs render a visual two-column-wide header that PyMuPDF sees as 2N columns where
        odd-indexed columns are `<name>_1` duplicates and contain only None in the data rows.
        This normalises to N columns so the LLM sees a clean structure.
        """
        n = len(headers)
        if n < 4 or n % 2 != 0:  # noqa: PLR2004
            return headers, data_rows

        originals = headers[::2]
        expected_dupes = [f"{h}_1" for h in originals]
        if headers[1::2] != expected_dupes:
            return headers, data_rows

        # Require that ≥80% of odd-column values are null in full-width rows.
        # Only full-width (n-col) rows are checked — shorter rows from subsequent pages
        # have real data at those positions but under a different column alignment.
        full_rows = [row for row in data_rows[:50] if len(row) == n]
        if not full_rows:
            return headers, data_rows
        odd_nulls = sum(
            1
            for row in full_rows
            for odd_i in range(1, n, 2)
            if row[odd_i] is None or str(row[odd_i]).strip() == ""
        )
        odd_total = len(full_rows) * (n // 2)
        if odd_total == 0 or odd_nulls / odd_total < 0.8:  # noqa: PLR2004
            return headers, data_rows

        new_headers = originals
        new_rows = []
        for row in data_rows:
            if len(row) == n:
                new_rows.append([row[i] for i in range(0, n, 2)])
            else:
                new_rows.append(list(row))
        return new_headers, new_rows

    def _is_mostly_null(self, data_rows: list[list]) -> bool:
        """Return True when PyMuPDF extracted structure but not cell content."""
        if not data_rows:
            return True
        total = sum(len(r) for r in data_rows)
        if total == 0:
            return True
        nulls = sum(1 for r in data_rows for v in r if v is None or v == "")
        return nulls / total > 0.9  # noqa: PLR2004

    # ------------------------------------------------------------------
    # Step 2: Render reference page
    # ------------------------------------------------------------------

    def _render_page_b64(self, page: fitz.Page) -> str:
        """Render a PDF page to a base64-encoded JPEG at 1× zoom.

        JPEG at 1× is ~5–10× smaller than PNG at 2×, keeping the reference
        image well within the model's token budget while still being readable
        for column-structure identification.
        """
        pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
        return base64.b64encode(pix.tobytes("jpeg", jpg_quality=70)).decode()

    # ------------------------------------------------------------------
    # Normal path: column-level correction
    # ------------------------------------------------------------------

    def _build_correction_prompt(self, headers: list, data_rows: list[list]) -> str:
        sample = [headers] + data_rows[: self.sample_rows]
        csv_lines = [",".join(f'"{v}"' if v else "" for v in row) for row in sample]
        sample_csv = "\n".join(csv_lines)
        header_list = ", ".join(f'"{h}"' for h in headers)
        return (
            "You are given an image of one page from a palm oil mill supply chain "
            "report and the raw table extracted from the full PDF by PyMuPDF.\n\n"
            "The PyMuPDF extraction may have these issues:\n"
            "- Adjacent columns merged into a single cell due to snap tolerance\n"
            "- Column headers with embedded newlines or non-standard names\n"
            "- Extra layout columns that should be dropped\n"
            "- Data rows may have a different number of cells than the header row\n"
            "- Multi-line cell content split into separate rows: a long value (e.g. a country\n"
            "  name spanning two lines) appears as two or more consecutive rows where the\n"
            "  continuation rows have fewer non-empty cells than a full record.\n"
            "  If you see this pattern, set continuation_anchor_column to the raw column that\n"
            "  is always non-empty in a real record row and always empty in continuation rows\n"
            "  (prefer Mill Name — every record has one and it never appears in overflow rows).\n"
            "  Also set continuation_merge_direction: 'up' if the continuation row comes AFTER\n"
            "  the main record row (Mill Name is in the top row, overflow is below), 'down' if\n"
            "  the continuation row comes BEFORE the main record row (overflow is above, Mill\n"
            "  Name is in the row below).\n\n"
            f"Standard column names for this dataset:\n{_EXPECTED_COLS_BULLET}\n\n"
            f"Raw extracted table sample (header + first {self.sample_rows} rows, CSV):\n"
            f"```\n{sample_csv}\n```\n\n"
            f"IMPORTANT CONSTRAINTS:\n"
            f"1. The raw_column field in each transformation MUST be an exact match to one of "
            f"the CSV header names listed above: {header_list}. "
            f"Do NOT use column names you see in the page image — use only the CSV header names.\n"
            f"2. Set skip_first_n_rows > 0 ONLY if the very first data row in the CSV sample "
            f"is an extra repeated header row (e.g. the same column names appear again as data). "
            f"Do NOT skip valid data rows.\n\n"
            "Compare the page image with the raw extraction and call `correct_table` "
            "with a transformation for each raw column."
        )

    _LLM_NO_OP = (0, [], None, "up")

    def _call_llm(
        self,
        headers: list,
        data_rows: list[list],
        ref_image_b64: str,
    ) -> tuple:
        """Ask the LLM for a column transformation spec via OpenRouter.

        Returns (skip_n, transformations, anchor_col, merge_dir).
        Falls back to _LLM_NO_OP on any error so callers can still apply
        the pdf_column_map fallback.
        """
        try:
            response = completion(
                model=self.model,
                max_tokens=4096,
                temperature=0,
                tools=[_CORRECTION_TOOL],
                tool_choice={"type": "function", "function": {"name": "correct_table"}},
                extra_body={
                    "provider": {"order": self.provider_order, "allow_fallbacks": True}
                },
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{ref_image_b64}"
                                },
                            },
                            {
                                "type": "text",
                                "text": self._build_correction_prompt(
                                    headers, data_rows
                                ),
                            },
                        ],
                    }
                ],
            )
            usage = getattr(response, "usage", None)
            if usage:
                self.token_usage["prompt_tokens"] += (
                    getattr(usage, "prompt_tokens", 0) or 0
                )
                self.token_usage["completion_tokens"] += (
                    getattr(usage, "completion_tokens", 0) or 0
                )
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason == "length":
                # Response was truncated — JSON will be incomplete; skip LLM result.
                return self._LLM_NO_OP
            tool_calls = getattr(choice.message, "tool_calls", None)
            if not tool_calls:
                return self._LLM_NO_OP
            args = json.loads(tool_calls[0].function.arguments)
            header_set = set(headers)
            transformations = [
                t
                for t in args.get("column_transformations", [])
                if t.get("raw_column") in header_set
            ]
            return (
                args.get("skip_first_n_rows", 0),
                transformations,
                args.get("continuation_anchor_column") or None,
                args.get("continuation_merge_direction") or "up",
            )
        except Exception:
            return self._LLM_NO_OP

    @staticmethod
    def _merge_rows(base: list, overflow: list) -> list:
        """Space-join non-empty overflow cells into base."""
        width = max(len(base), len(overflow))
        merged: list = []
        for k in range(width):
            bv = base[k] if k < len(base) else None
            ov = overflow[k] if k < len(overflow) else None
            ov_str = str(ov).strip() if ov and str(ov).strip() else ""
            bv_str = str(bv).strip() if bv and str(bv).strip() else ""
            if ov_str:
                merged.append((bv_str + " " + ov_str).strip() if bv_str else ov)
            else:
                merged.append(bv)
        return merged

    @staticmethod
    def _merge_by_anchor(
        data_rows: list[list],
        anchor_idx: int,
        direction: str = "up",
    ) -> list[list]:
        """Merge continuation rows (empty anchor) into the adjacent record row.

        direction='up': continuation row comes AFTER the main row — merge it up
          into the preceding row (original behaviour).
        direction='down': continuation row comes BEFORE the main row — merge it
          down into the following row that has a non-empty anchor.
        """

        def _is_continuation(row: list) -> bool:
            val = row[anchor_idx] if anchor_idx < len(row) else None
            return not val or not str(val).strip()

        result: list[list] = []
        if direction == "down":
            for row in data_rows:
                if _is_continuation(row):
                    result.append(list(row))
                elif result and _is_continuation(result[-1]):
                    result[-1] = PyMuPDFLLMParser._merge_rows(list(row), result[-1])
                else:
                    result.append(list(row))
        else:
            for row in data_rows:
                if _is_continuation(row) and result:
                    result[-1] = PyMuPDFLLMParser._merge_rows(result[-1], list(row))
                else:
                    result.append(list(row))
        return result

    def _apply_transformations(
        self,
        headers: list,
        data_rows: list[list],
        skip_first_n_rows: int,
        transformations: list[dict],
        continuation_anchor_column: str | None = None,
        continuation_merge_direction: str = "up",
        allow_merge: bool = True,
    ) -> pd.DataFrame:
        """Apply rename / split / drop transformations to all raw data rows."""
        header_index = {str(h): i for i, h in enumerate(headers)}

        # allow_merge=False is set for borderless-table PDFs where text-based extraction
        # already produces one complete row per record with no continuation rows.
        if allow_merge and continuation_anchor_column:
            anchor_idx = header_index.get(continuation_anchor_column)
            if anchor_idx is not None:
                data_rows = self._merge_by_anchor(
                    data_rows, anchor_idx, continuation_merge_direction
                )

        data_rows = data_rows[skip_first_n_rows:]

        # Indices of drop columns — these are often absent in subsequent pages
        # (e.g. an empty structural column that only appeared in the first-page header).
        # For rows shorter than the header, insert None at those positions to realign.
        drop_indices = sorted(
            header_index[t["raw_column"]]
            for t in transformations
            if t["action"] == "drop" and t["raw_column"] in header_index
        )
        n_header = len(headers)
        aligned_rows = []
        for row in data_rows:
            row = list(row)
            for idx in drop_indices:
                if len(row) < n_header and idx <= len(row):
                    row.insert(idx, None)
            aligned_rows.append(row)
        data_rows = aligned_rows

        result_series: dict[str, list] = {}

        for t in transformations:
            raw_col = t["raw_column"]
            action = t["action"]
            col_idx = header_index.get(raw_col)

            if col_idx is None or action == "drop":
                continue

            col_values = [
                row[col_idx] if col_idx < len(row) else None for row in data_rows
            ]

            if action == "rename":
                target = t.get("target", "")
                if target in EXPECTED_COLUMNS:
                    result_series[target] = [v or "" for v in col_values]

            elif action == "split":
                targets = t.get("targets", [])
                sep = t.get("split_separator", r"\s+")
                if len(targets) == 2:  # noqa: PLR2004
                    first_parts, second_parts = [], []
                    for v in col_values:
                        parts = re.split(sep, str(v) if v else "", maxsplit=1)
                        first_parts.append(parts[0] if parts else "")
                        second_parts.append(parts[1] if len(parts) > 1 else "")
                    if targets[0] in EXPECTED_COLUMNS:
                        result_series[targets[0]] = first_parts
                    if targets[1] in EXPECTED_COLUMNS:
                        result_series[targets[1]] = second_parts

        if not result_series:
            return pd.DataFrame()

        out = pd.DataFrame(result_series)
        keep = [c for c in EXPECTED_COLUMNS if c in out.columns]
        out = out[keep]
        return out[out.replace("", pd.NA).notna().any(axis=1)].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Fallback path: LLM extracts rows directly from page images
    # ------------------------------------------------------------------

    def _col_mapping_from_transformations(
        self, transformations: list[dict], headers: list
    ) -> list[str]:
        """Derive ordered standard column names from a transformation spec."""
        std_cols = []
        for raw_col in [str(h) for h in headers]:
            for t in transformations:
                if t["raw_column"] != raw_col:
                    continue
                if t["action"] == "rename":
                    target = t.get("target", "")
                    if target in EXPECTED_COLUMNS:
                        std_cols.append(target)
                elif t["action"] == "split":
                    for tgt in t.get("targets", []):
                        if tgt in EXPECTED_COLUMNS:
                            std_cols.append(tgt)
                break
        return std_cols

    def _extract_page_rows(
        self, page_image_b64: str, columns: list[str]
    ) -> list[list[str]]:
        """Extract table rows from a single page image via LLM."""
        cols_str = ", ".join(columns)
        prompt = (
            f"Extract all data rows from the table in this page image.\n"
            f"The table columns in order are: {cols_str}\n\n"
            "Call `extract_rows` with every data row you can see. "
            "Do not include the header row. Return an empty list if there are no data rows."
        )
        response = completion(
            model=self.model,
            max_tokens=16384,
            temperature=0,
            tools=[_EXTRACTION_TOOL],
            tool_choice={"type": "function", "function": {"name": "extract_rows"}},
            extra_body={
                "provider": {"order": self.provider_order, "allow_fallbacks": True}
            },
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{page_image_b64}"
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        usage = getattr(response, "usage", None)
        if usage:
            self.token_usage["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.token_usage["completion_tokens"] += (
                getattr(usage, "completion_tokens", 0) or 0
            )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError(
                "LLM response was truncated (hit max_tokens) while extracting rows — "
                "the page may have too many rows. Consider splitting the page or "
                "increasing max_tokens further."
            )
        tool_call = choice.message.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        return args["rows"]

    def _render_page_strip_b64(
        self, page: fitz.Page, y0_frac: float, y1_frac: float
    ) -> str:
        """Render a horizontal strip of a page [y0_frac, y1_frac] as base64 PNG."""
        r = page.rect
        clip = fitz.Rect(
            r.x0, r.y0 + y0_frac * r.height, r.x1, r.y0 + y1_frac * r.height
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip)
        return base64.b64encode(pix.tobytes("png")).decode()

    def _extract_pages_via_llm(
        self,
        doc: fitz.Document,
        first_table_page: int,
        columns: list[str],
        strips: int = 2,
    ) -> pd.DataFrame:
        """Extract all table pages via LLM image reading when PyMuPDF cell values are null.

        Each page is split into `strips` horizontal slices so the LLM response
        stays within token limits for dense pages.
        """
        all_rows = []
        for i in range(first_table_page, len(doc)):
            page = doc[i]
            if not page.get_text().strip():
                continue
            for s in range(strips):
                y0 = s / strips
                y1 = (s + 1) / strips
                strip_image_b64 = self._render_page_strip_b64(page, y0, y1)
                rows = self._extract_page_rows(strip_image_b64, columns)
                all_rows.extend(rows)

        if not all_rows:
            return pd.DataFrame(columns=columns)

        n = len(columns)
        padded = [(r + [""] * n)[:n] for r in all_rows]
        return pd.DataFrame(padded, columns=columns)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Extract table with PyMuPDF then use Claude to correct column structure.

        Falls back to LLM image-based row extraction when PyMuPDF returns null cell values.

        Args:
            pdf_bytes: Raw PDF bytes.

        Returns:
            DataFrame with columns mapped to EXPECTED_COLUMNS.
        """
        min_row = 10
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        all_rows, first_table_page, used_borderless_fallback = self._extract_raw(doc)

        if not all_rows:
            return pd.DataFrame()

        headers = self._deduplicate_headers(all_rows[0])
        data_rows = all_rows[1:]
        headers, data_rows = self._normalize_doubled_headers(headers, data_rows)
        data_rows = self._realign_shifted_rows(headers, data_rows)

        # Prefer the second table page as the reference image: it shows the stable
        # data structure rather than a potentially unusual first-page header layout.
        # Exception: for borderless PDFs (text-based fallback), every page is a
        # separate table section, so the first page matches the CSV sample best.
        ref_page_idx = first_table_page
        if not used_borderless_fallback:
            for i in range(first_table_page + 1, len(doc)):
                if (
                    doc[i]
                    .find_tables(
                        snap_x_tolerance=self.snap_x_tolerance,
                        snap_y_tolerance=self.snap_y_tolerance,
                    )
                    .tables
                ):
                    ref_page_idx = i
                    break
        ref_image_b64 = self._render_page_b64(doc[ref_page_idx])
        skip_n, transformations, continuation_anchor_col, continuation_merge_dir = (
            self._call_llm(headers, data_rows, ref_image_b64)
        )

        # Override LLM decisions for columns already in pdf_column_map.
        # The map represents human-verified mappings; the LLM should not override them.
        transformations = [
            (
                {
                    "raw_column": t["raw_column"],
                    "action": "rename",
                    "target": self._pdf_column_map[
                        self._normalize_header(t["raw_column"])
                    ],
                }
                if self._normalize_header(t["raw_column"]) in self._pdf_column_map
                else t
            )
            for t in transformations
        ]

        # Fallback: auto-apply pdf_column_map for headers the LLM didn't cover.
        covered = {t["raw_column"] for t in transformations}
        for header in headers:
            norm = self._normalize_header(header)
            if header not in covered and norm in self._pdf_column_map:
                transformations.append(
                    {
                        "raw_column": header,
                        "action": "rename",
                        "target": self._pdf_column_map[norm],
                    }
                )

        # For borderless PDFs the y_min clip in _extract_text_based already excluded
        # everything above the header row, so no rows need to be skipped.
        if used_borderless_fallback:
            skip_n = 0

        if (
            self._is_mostly_null(data_rows[skip_n:])
            or len(data_rows[skip_n:]) < min_row
        ):
            std_columns = self._col_mapping_from_transformations(
                transformations, headers
            )
            return self._extract_pages_via_llm(doc, first_table_page, std_columns)

        return self._apply_transformations(
            headers,
            data_rows,
            skip_n,
            transformations,
            continuation_anchor_col,
            continuation_merge_dir,
            allow_merge=not used_borderless_fallback,
        )
