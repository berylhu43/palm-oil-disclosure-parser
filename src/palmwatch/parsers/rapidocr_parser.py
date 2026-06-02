"""Table-cropped OCR parser using pdfplumber structure + RapidOCR."""

import io
import re

import pandas as pd
import pdfplumber
from rapidocr_onnxruntime import RapidOCR

from palmwatch.common import (
    EXPECTED_COLUMNS,
    normalize_and_filter_columns,
    normalize_column,
)
from palmwatch.parser import Parser

MIN_HEADER_NONEMPTY_CELLS = 2
RAPIDOCR_BOX_TEXT_CONF_LEN = 3
RAPIDOCR_BOX_TEXT_LEN = 2


class RapidOCRParser(Parser):
    """Extract PDF tables using pdfplumber structure and table-cropped RapidOCR.

    This parser:
    - Uses pdfplumber to detect table structure (rows, cells, bounding boxes)
    - Crops each table region and runs RapidOCR on the cropped image
    - Maps OCR outputs back to PDF coordinates
    - Assigns OCR text to cells based on spatial alignment
    """

    # Mapping of messy / inconsistent headers to standardized column names
    HEADER_RENAMES = {
        "(Company Group)": "Group Company Name",
        "Other Parent Company Name": "Group Company Name",
        "Other Parent Company Name (Company Group)": "Group Company Name",
        "Other Parent Company Name\n(Company Group)": "Group Company Name",
        "L o ngitude": "Longitude",
    }

    def __init__(
        self,
        resolution: int = 300,
        crop_padding: int = 5,
        min_overlap: float = 0.05,
    ) -> None:
        """Initialize parser with OCR and tuning parameters.

        Args:
            resolution: DPI for rendering cropped images before OCR
            crop_padding: Padding (in pixels) added around table bbox
            min_overlap: Minimum overlap ratio for word-cell assignment (unused here but kept for extensibility)
        """
        self.ocr = RapidOCR()
        self.resolution = resolution
        self.crop_padding = crop_padding
        self.min_overlap = min_overlap

    @staticmethod
    def _collapse_sparse_row(row: list[str]) -> list[str]:
        """Remove empty cells caused by pdfplumber over-segmenting columns."""
        return [str(x).strip() for x in row if str(x).strip() != ""]

    @staticmethod
    def _looks_oversegmented(row: list[str], headers: list[str] | None = None) -> bool:
        """Detect rows where pdfplumber created many fake empty cells."""
        non_empty_idx = [i for i, x in enumerate(row) if str(x).strip()]

        if len(non_empty_idx) < MIN_HEADER_NONEMPTY_CELLS:
            return False

        too_wide = headers is not None and len(row) > len(headers)
        very_sparse = row.count("") > len(row) / 2

        return too_wide and very_sparse

    @staticmethod
    def _clean_text(x: object) -> str:
        """Normalize text by stripping whitespace and collapsing multiple spaces."""
        if x is None:
            return ""
        x = str(x).strip()
        return re.sub(r"\s+", " ", x)

    @classmethod
    def _clean_header_text(cls: type["RapidOCRParser"], x: object) -> str:
        """Clean header text and apply known header renaming rules."""
        x = cls._clean_text(x)
        return cls.HEADER_RENAMES.get(x, x)

    @staticmethod
    def _is_header_row(row: list[str]) -> bool:
        """Heuristic to detect if a row is a header row.

        Looks for key column names like 'mill name' and 'country'.
        """
        row_text = " | ".join(str(x).strip().lower() for x in row)
        return "mill name" in row_text and "country" in row_text

    def _find_table_headers(
        self,
        table: object,
        page: pdfplumber.page.Page,
        max_scan: int = 5,
    ) -> tuple[int, list[str]] | tuple[None, None]:
        """Scan the first few rows to detect column headers, handling multi-row headers.

        Accumulates column positions across rows using normalize_column so that
        headers split across two rows (e.g. loreal 2017) are detected correctly.

        Returns (last_header_row_index, ordered_header_list) or (None, None).
        """
        col_map: dict[int, str] = {}
        raw_col_texts: dict[int, str] = {}
        last_header_row_idx: int | None = None

        for i, row in enumerate(table.rows[:max_scan]):
            row_texts = [
                self._clean_text(page.within_bbox(cell).extract_text())
                if cell is not None
                else ""
                for cell in row.cells
            ]

            for col_idx, text in enumerate(row_texts):
                canonical = normalize_column(self._clean_header_text(text))
                if canonical in EXPECTED_COLUMNS:
                    col_map[col_idx] = canonical
                    last_header_row_idx = i
                elif text.strip() and col_idx not in raw_col_texts:
                    raw_col_texts[col_idx] = text.strip()

            found = set(col_map.values())
            if "Mill Name" in found and (
                "Country" in found
                or "Latitude" in found
                or "Longitude" in found
                or "UML ID" in found
                or "Mill Company Name" in found
            ):
                n_cols = (
                    len(table.rows[0].cells)
                    if table.rows
                    else max(col_map, default=0) + 1
                )
                headers = [
                    col_map.get(idx) or raw_col_texts.get(idx) or f"col_{idx}"
                    for idx in range(n_cols)
                ]
                return last_header_row_idx, headers

        return None, None

    @staticmethod
    def _row_is_nonempty(row: list[str]) -> bool:
        """Check if a row contains any non-empty values."""
        return any(str(x).strip() for x in row)

    @staticmethod
    def _clean_coordinate(value: object) -> float | None:
        r"""Extract numeric coordinate (latitude/longitude) from messy strings.

        Handles:
        - commas vs dots (e.g. "-1,96389" → -1.96389)
        - DMS format (e.g. "2° 39' 5\"N", "5° 28' 49,32\" S", "150 5'5,82\" E")
        - plain decimal strings
        """
        if pd.isna(value) or str(value).strip() == "":
            return None

        s = str(value).strip().replace(",", ".")

        # DMS: degrees/minutes/seconds with optional direction letter
        if "'" in s or "°" in s:
            dms = re.search(
                r"(\d+(?:\.\d+)?)\s*°?\s*(\d+(?:\.\d+)?)\s*'\s*(\d+(?:\.\d+)?)",
                s,
            )
            if dms:
                d, m, sec = dms.groups()
                decimal = float(d) + float(m) / 60 + float(sec) / 3600
                suffix = s[dms.end() :].strip()[:3]
                if re.search(r"[SWsw]", suffix):
                    decimal = -decimal
                return round(decimal, 6)

        match = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(match.group()) if match else None

    @staticmethod
    def _bbox_overlap(
        word_row: pd.Series,
        bbox: tuple[float, float, float, float],
        min_overlap: float,
    ) -> bool:
        """Compute whether an OCR word overlaps sufficiently with a bounding box.

        Args:
            word_row: OCR word row with position + size
            bbox: target bounding box (x0, y0, x1, y1)
            min_overlap: minimum required overlap ratio

        Returns:
            True if overlap ratio >= threshold, else False
        """
        wx0 = float(word_row["page_left"])
        wy0 = float(word_row["page_top"])
        wx1 = wx0 + float(word_row["page_width"])
        wy1 = wy0 + float(word_row["page_height"])

        x0, y0, x1, y1 = bbox

        # Compute intersection box
        inter_x0 = max(wx0, x0)
        inter_y0 = max(wy0, y0)
        inter_x1 = min(wx1, x1)
        inter_y1 = min(wy1, y1)

        if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
            return False

        inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
        word_area = (wx1 - wx0) * (wy1 - wy0)

        if word_area <= 0:
            return False

        return (inter_area / word_area) >= min_overlap

    def _crop_bbox(
        self,
        page: pdfplumber.page.Page,
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """Expand a table bounding box with padding while keeping it within page bounds.

        Ensures we do not miss edge text --> OCR works better
        """
        x0, top, x1, bottom = bbox

        return (
            max(0, x0 - self.crop_padding),
            max(0, top - self.crop_padding),
            min(page.width, x1 + self.crop_padding),
            min(page.height, bottom + self.crop_padding),
        )

    def _run_ocr_on_table_crop(
        self,
        page: pdfplumber.page.Page,
        table_bbox: tuple[float, float, float, float],
    ) -> pd.DataFrame:
        """Run OCR on a cropped table region and return detected words with coordinates.

        Steps:
        1. Crop table area
        2. Convert to image
        3. Run RapidOCR
        4. Convert OCR outputs into structured DataFrame
        5. Map image coordinates back to PDF coordinates
        """
        crop_bbox = self._crop_bbox(page, table_bbox)  # adds padding
        crop_x0, crop_top, _, _ = (
            crop_bbox  # stores where crop starts on the original PDF page
        )

        # Crops the table area and turns it into an image for OCR.
        cropped_page = page.crop(crop_bbox)
        img = cropped_page.to_image(resolution=self.resolution).original

        result, _ = self.ocr(img)  # runs OCR

        if not result:
            return pd.DataFrame()

        rows = []

        # Convert OCR output into structured rows
        for item in result:
            if len(item) == RAPIDOCR_BOX_TEXT_CONF_LEN:
                box, text, _conf = item  # box, text, confidence score
            elif len(item) == RAPIDOCR_BOX_TEXT_LEN:
                box, text = item
            else:
                continue

            text = self._clean_text(text)
            if not text:
                continue

            # Extract bounding box coordinates (in image pixels)
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]

            left = min(xs)
            top = min(ys)
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)

            rows.append(
                {
                    "text": text,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                }
            )

        ocr_df = pd.DataFrame(rows)

        if ocr_df.empty:
            return ocr_df

        # Compute scaling factors between image and PDF space
        scale_x = img.width / cropped_page.width
        scale_y = img.height / cropped_page.height

        # Map OCR coordinates back to PDF coordinate system
        ocr_df["page_left"] = crop_x0 + (ocr_df["left"].astype(float) / scale_x)
        ocr_df["page_top"] = crop_top + (ocr_df["top"].astype(float) / scale_y)
        ocr_df["page_width"] = ocr_df["width"].astype(float) / scale_x
        ocr_df["page_height"] = ocr_df["height"].astype(float) / scale_y

        return ocr_df

    def _extract_cell_text(
        self, cell: tuple[float, float, float, float], ocr_df: pd.DataFrame
    ) -> str:
        """Extract OCR text whose center falls inside one pdfplumber cell.

        Strategy:
        - Compute center of each OCR word
        - Select words whose centers fall within cell bounds
        - Sort top-to-bottom, left-to-right
        - Concatenate into final cell text
        """
        if cell is None or ocr_df.empty:
            return ""

        x0, top, x1, bottom = cell

        ocr_words_df = ocr_df.copy()
        ocr_words_df["x_center"] = (
            ocr_words_df["page_left"] + ocr_words_df["page_width"] / 2
        )
        ocr_words_df["y_center"] = (
            ocr_words_df["page_top"] + ocr_words_df["page_height"] / 2
        )

        # Filter words that fall inside the cell
        cell_words = ocr_words_df[
            (ocr_words_df["x_center"] >= x0)
            & (ocr_words_df["x_center"] <= x1)
            & (ocr_words_df["y_center"] >= top)
            & (ocr_words_df["y_center"] <= bottom)
        ].sort_values(["page_top", "page_left"])

        text = " ".join(cell_words["text"].astype(str).tolist())
        return self._clean_text(text)

    # Columns kept from the first row when merging a continuation.
    _ANCHOR_COLS = {"Country", "Province", "Latitude", "Longitude"}

    @staticmethod
    def _is_continuation_row(row_a: object, row_b: object, tol: float = 1.0) -> bool:
        """Return True if row_b is a wrapped-cell continuation of row_a.

        When a PDF cell wraps across multiple lines, pdfplumber splits it into
        sub-rows whose top boundaries fall within the original row's y-range.
        Any row whose top starts inside row_a's vertical span (not at the bottom
        edge) is treated as a continuation. A new data row always starts at or
        after row_a's bottom boundary.
        """
        non_none_a = [c for c in row_a.cells if c is not None]
        non_none_b = [c for c in row_b.cells if c is not None]

        if not non_none_a or not non_none_b:
            return False

        y0_a = min(c[1] for c in non_none_a)
        y1_a = max(c[3] for c in non_none_a)
        y0_b = min(c[1] for c in non_none_b)

        if not (y0_a < y0_b < y1_a - tol):
            return False

        # Real continuation rows are sparse — only the wrapped cell has content.
        # If row_b has as many cells as row_a it's a real data row, not a continuation.
        return len(non_none_b) < len(non_none_a) * 0.5

    @staticmethod
    def _merge_continuation(
        prev: list[str], cont: list[str], headers: list[str]
    ) -> list[str]:
        """Merge a continuation row into the previous row.

        Anchor columns are kept from the first row. Text columns get the
        continuation value appended only when it differs from the existing
        value — pdfplumber copies repeated values across wrapped rows, so
        identical values are skipped to avoid duplication.
        """
        merged = list(prev)
        for i, (prev_val, curr_val) in enumerate(zip(prev, cont)):
            col = headers[i] if i < len(headers) else ""
            if col in RapidOCRParser._ANCHOR_COLS:
                continue
            curr_str = str(curr_val).strip()
            prev_str = str(prev_val).strip()
            if curr_str and curr_str != prev_str:
                merged[i] = f"{prev_str} {curr_str}".strip() if prev_str else curr_str
        return merged

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Main entry point: parse PDF bytes and return structured DataFrame.

        Workflow:
        - Iterate through pages and tables
        - Detect headers
        - Run OCR on table crops
        - Extract cell-level text
        - Clean and normalize output
        """
        all_rows: list[list[str]] = []
        final_headers: list[str] | None = None

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                tables = page.find_tables()

                if not tables:
                    continue

                for table in tables:
                    if not table.rows:
                        continue

                    # Run OCR once per table
                    ocr_df = self._run_ocr_on_table_crop(page, table.bbox)

                    # Detect headers across potentially multiple header rows
                    header_row_idx, detected_headers = self._find_table_headers(
                        table, page
                    )

                    if detected_headers is not None:
                        final_headers = detected_headers
                        start_row = header_row_idx + 1
                    else:
                        if final_headers is None:
                            continue
                        start_row = 0

                    # Process table rows
                    last_appended_plumber_row = None
                    for row in table.rows[start_row:]:
                        out_row = [
                            self._extract_cell_text(cell, ocr_df) for cell in row.cells
                        ]

                        out_row = [self._clean_text(x) for x in out_row]

                        # When the row is wider than the headers, try compacting
                        # all empty cells. Only use the compact version if it
                        # matches the expected column count — avoids losing data.
                        if final_headers is not None and len(out_row) > len(
                            final_headers
                        ):
                            compact = self._collapse_sparse_row(out_row)
                            if len(compact) == len(final_headers):
                                out_row = compact
                            elif (
                                len(compact) == len(final_headers) + 1
                                and compact[0].isdigit()
                            ):
                                out_row = compact[1:]

                        # Drop leading row number when present
                        if (
                            final_headers is not None
                            and len(out_row) == len(final_headers) + 1
                            and str(out_row[0]).isdigit()
                        ):
                            out_row = out_row[1:]

                        if (
                            self._row_is_nonempty(out_row)
                            and not self._is_header_row(out_row)
                            and len(out_row) == len(final_headers)
                        ):
                            # When a PDF cell wraps across lines, pdfplumber
                            # splits it into multiple rows that share the same
                            # physical cell bbox. Detect by checking for any
                            # shared cell between consecutive pdfplumber rows
                            # and merge instead of appending a phantom row.
                            if (
                                all_rows
                                and last_appended_plumber_row is not None
                                and self._is_continuation_row(
                                    last_appended_plumber_row, row
                                )
                            ):
                                all_rows[-1] = self._merge_continuation(
                                    all_rows[-1], out_row, final_headers
                                )
                            else:
                                all_rows.append(out_row)
                                last_appended_plumber_row = row

        if final_headers is None:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        result_df = pd.DataFrame(all_rows, columns=final_headers)

        # Normalize header names
        result_df = result_df.rename(columns=self.HEADER_RENAMES)

        # Clean coordinates
        for col in ["Latitude", "Longitude"]:
            if col in result_df.columns:
                result_df[col] = result_df[col].apply(self._clean_coordinate)
                result_df[col] = pd.to_numeric(result_df[col], errors="coerce")

        return normalize_and_filter_columns(result_df)
