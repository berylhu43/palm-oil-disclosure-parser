r"""Surya layout+OCR parser with an RLHF-style human-feedback loop.

Pipeline (one run per PDF):

    1. Render each page to an image with PyMuPDF.
    2. Run Surya's ``LayoutPredictor`` on every page and keep only the
       regions labelled ``Table`` - this is the "dedicated layout
       analysis model" from the slide.
    3. Run Surya's ``TableRecPredictor`` on each table crop to recover
       the row / column / cell grid.
    4. OCR each table crop once with Surya's
       ``DetectionPredictor`` + ``RecognitionPredictor`` and assign text
       to the table grid by snapping each line to the nearest row and
       column bbox (plus splitting wide lines across multiple columns when
       they overlap several column bands).
    5. Concatenate tables across pages and normalize column headers to
       ``EXPECTED_COLUMNS``.
    6. Apply a per-PDF corrections JSON if one exists - this is the
       "RLHF" step: every time a human reviews output and checks in
       corrections, the next run on that PDF is automatically better.

Corrections JSON schema
Files live in ``corrections_dir`` (default ``$DATA_DIR/rlhf_corrections``)
and can be named either ``{pdf_key}.json`` (the relative path stem, e.g.
``hershey/2023H2_hershey.json``) or ``{sha1_prefix}.json`` (first 12 chars
of the SHA1 of the PDF bytes).

Supported keys (all optional)::

    {
      "header_overrides": ["UML ID", "Mill Company Name", ...],
      "column_rename":    {"Raw Header": "Canonical Name"},
      "regex_replace":    [{"column": "Mill Name",
                            "pattern": "\\s+",
                            "replacement": " "}],
      "drop_where":       {"UML ID": "^(None|HEADER|PAGE)"},
      "drop_rows":        [0, 5, 10],
      "cell_overrides":   [{"row": 2, "column": "Latitude", "value": 1.23}]
    }
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pandas as pd
from PIL import Image

from palmwatch.common import EXPECTED_COLUMNS, normalize_and_filter_columns
from palmwatch.parser import Parser
from palmwatch.settings import DATA_DIR

logger = logging.getLogger(__name__)

_MIN_COL_OVERLAP_FRAC = 0.25
_MIN_SPLIT_OVERLAPS = 2
_MIN_SPLIT_TOKENS = 2
_MIN_ROWS_FOR_BODY = 2


# Surya's recognizer wraps bold/italic spans in HTML-style tags
# (<b>Mill Name</b>, <i>Pahang</i>, ...).  Those tags leak into both
# headers and cell values and break downstream column normalization
# (e.g. "<b>Mill Name</b>" doesn't match EXPECTED_COLUMNS).  Strip them
# uniformly at the OCR-text-assignment boundary.
_OCR_TAG_RE = re.compile(r"</?[bi]>", re.IGNORECASE)


def _clean_ocr_text(text: str) -> str:
    """Remove Surya formatting tags and collapse whitespace."""
    return _OCR_TAG_RE.sub("", text).strip()


_PREDICTORS: dict[str, Any] = {}


def _prepare_surya_torch_device() -> None:
    """Set ``TORCH_DEVICE`` before any ``surya`` import builds ``settings``.

    Surya reads this from the environment when its ``settings`` singleton is
    loaded.  Although Surya defaults to MPS when CUDA is absent, pinning
    ``mps`` here avoids subtle ordering issues with lazy imports.

    Override by exporting ``TORCH_DEVICE`` (e.g. ``cpu`` to debug or if MPS is
    unstable on your OS/PyTorch build).
    """
    if os.environ.get("TORCH_DEVICE"):
        return

    import torch

    if torch.cuda.is_available():
        return

    if torch.backends.mps.is_available():
        os.environ["TORCH_DEVICE"] = "mps"
        logger.info(
            "Surya will use Apple Metal (MPS); set TORCH_DEVICE=cpu to disable."
        )


def _get_predictors() -> dict[str, Any]:
    """Lazily build Surya predictors once per process.

    Model weights (a few hundred MB) are downloaded on first call and
    cached by Surya.  Subsequent parses reuse the same instances.
    """
    if _PREDICTORS:
        return _PREDICTORS

    _prepare_surya_torch_device()

    logger.info(
        "Loading Surya predictors (first run: may download model weights; "
        "this step often takes several minutes and has no sub-progress bar)."
    )
    from surya.detection import DetectionPredictor
    from surya.foundation import FoundationPredictor
    from surya.layout import LayoutPredictor
    from surya.recognition import RecognitionPredictor
    from surya.settings import settings
    from surya.table_rec import TableRecPredictor

    foundation = FoundationPredictor()
    layout_foundation = FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT)
    _PREDICTORS.update(
        det=DetectionPredictor(),
        rec=RecognitionPredictor(foundation),
        layout=LayoutPredictor(layout_foundation),
        table_rec=TableRecPredictor(),
    )
    return _PREDICTORS


class SuryaRLHFParser(Parser):
    """Layout-aware OCR + human-feedback corrections (Surya backbone).

    Approximates the "Custom OCR + RLHF" approach in the slide: a
    dedicated layout model finds tables, a table-recognition model
    recovers cell structure, Surya OCR fills in the text, and a
    per-PDF JSON of corrections is applied afterwards - the "human
    feedback" loop.
    """

    def __init__(
        self,
        corrections_dir: str | Path | None = None,
        dpi: int = 250,
        ocr_langs: tuple[str, ...] = ("en",),
        crop_pad_frac: float = 0.06,
    ) -> None:
        """Create a SuryaRLHFParser.

        Args:
            corrections_dir: Directory of correction JSON files.  Defaults
                to ``$DATA_DIR/rlhf_corrections``.
            dpi: Page rendering resolution.  250 balances narrow-column
                OCR quality and memory; use 200 if you hit OOM or MPS
                instability, or 300 for difficult scans (may require more RAM).
            ocr_langs: Languages to prefer for OCR.  Surya auto-detects
                most of the time; this is just a hint.
            crop_pad_frac: Fraction of page dimensions to pad the layout
                Table bbox on each side.  Keeps narrow edge columns (e.g.
                UML IDs) from being clipped by an over-tight layout
                prediction.
        """
        self.corrections_dir = (
            Path(corrections_dir) if corrections_dir else DATA_DIR / "rlhf_corrections"
        )
        self.dpi = int(dpi)
        self.ocr_langs = tuple(ocr_langs)
        self.crop_pad_frac = float(crop_pad_frac)
        self._key: str | None = None

    # Parser API

    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Run layout + table-rec + OCR, then apply RLHF corrections."""
        sha = hashlib.sha1(pdf_bytes, usedforsecurity=False).hexdigest()[:12]
        pages = self._render_pages(pdf_bytes)
        logger.info(
            "SuryaRLHFParser: key=%s sha=%s pages=%d",
            self._key,
            sha,
            len(pages),
        )
        if not pages:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        predictors = _get_predictors()

        # Step 2: layout detection to find Table regions.
        layout_results = predictors["layout"](pages)
        table_crops: list[Image.Image] = []
        for page, layout in zip(pages, layout_results, strict=False):
            for box in getattr(layout, "bboxes", []) or []:
                if getattr(box, "label", "") != "Table":
                    continue
                crop = self._crop(page, box.bbox)
                if crop is not None:
                    table_crops.append(crop)

        if not table_crops:
            logger.info("No Table regions detected by layout model.")
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        # Step 3: table-recognition on each table crop.
        table_results = predictors["table_rec"](table_crops)

        # Step 4: OCR each table crop once and map text lines to cells.
        # Recent Surya drops the per-image `langs` argument (it auto-detects);
        # the positional 2nd arg is now `task_names`.  We just rely on the
        # default OCR task and pass the crops + the detector.
        # math_mode=False keeps plain ASCII for numbers (otherwise Surya wraps
        # negative decimals in <math>...</math>, which breaks downstream parsing).
        ocr_results = predictors["rec"](
            table_crops,
            det_predictor=predictors["det"],
            math_mode=False,
        )

        page_dfs: list[pd.DataFrame] = []
        first_header: list[str] | None = None

        for i, (crop_img, table_result, ocr_result) in enumerate(
            zip(table_crops, table_results, ocr_results, strict=False)
        ):
            n_r = len(getattr(table_result, "rows", []) or [])
            n_c = len(getattr(table_result, "cols", []) or [])
            logger.info(
                "crop %d: size=%dx%d rows=%d cols=%d",
                i,
                crop_img.width,
                crop_img.height,
                n_r,
                n_c,
            )
            table_df, header = self._table_to_df(table_result, ocr_result)
            if table_df is None or table_df.empty:
                continue
            if first_header is None and header is not None:
                first_header = header
            # Force every page's DataFrame to use the first page's header
            # (positional, not by OCR string).  Continuation pages often
            # OCR the header row slightly differently - or not at all - so
            # naively concat-ing by column name scatters the same physical
            # column across multiple output columns and drops long headers
            # like "Parent Company Name" entirely.  Snapping by position
            # is the right move whenever TableRec returns the same column
            # count across pages, which is the common case.
            if first_header is not None and len(first_header) == table_df.shape[1]:
                table_df.columns = first_header
            page_dfs.append(table_df)

        if not page_dfs:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        # Concat requires unique column labels on every frame. OCR headers can still
        # collide after ``_unique_headers`` (e.g. a cell literally reads ``foo__dup1``).
        # Align purely by position: temporary RangeIndex columns, then restore names.
        aligned = [
            df.set_axis(pd.RangeIndex(df.shape[1]), axis=1, copy=False)
            for df in page_dfs
        ]
        combined = pd.concat(aligned, ignore_index=True)

        n_cols = combined.shape[1]
        if first_header is not None and len(first_header) == n_cols:
            combined.columns = self._unique_headers(list(first_header))
        else:
            combined.columns = [f"col_{i}" for i in range(n_cols)]
            if first_header is not None:
                logger.warning(
                    "first_header length %d != combined width %d; using generic col_* names",
                    len(first_header),
                    n_cols,
                )

        # Drop rows on later pages that are just a repeat of the header.
        if first_header is not None and len(first_header) == n_cols:
            header_norm = [str(h).strip() for h in first_header]
            mask = combined.apply(
                lambda r: [str(v).strip() for v in r.to_numpy()] == header_norm,
                axis=1,
            )
            combined = combined[~mask].reset_index(drop=True)

        combined = normalize_and_filter_columns(combined)

        corrections = self._load_corrections(sha)
        if corrections:
            combined = self._apply_corrections(combined, corrections)

        return combined

    # Rendering + geometry helpers

    def _render_pages(self, pdf_bytes: bytes) -> list[Image.Image]:
        """Render every page of the PDF to a PIL RGB image at ``self.dpi``."""
        images: list[Image.Image] = []
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            for page in doc:
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                images.append(
                    Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                )
        finally:
            doc.close()
        return images

    def _crop(self, image: Image.Image, bbox: list[float]) -> Image.Image | None:
        """Crop a bbox from an image, padded generously to keep edge columns.

        The layout model occasionally predicts a Table bbox that is
        slightly too tight on the left/right, clipping narrow columns
        like a UML ID.  We widen by ``crop_pad_frac`` of page dimensions
        on each side (clamped to page bounds) so the table crop reliably
        includes every column.
        """
        x1, y1, x2, y2 = (int(v) for v in bbox)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.width, x2)
        y2 = min(image.height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        pad_x = max(8, int(image.width * self.crop_pad_frac))
        pad_y = max(4, int(image.height * self.crop_pad_frac * 0.4))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(image.width, x2 + pad_x)
        y2 = min(image.height, y2 + pad_y)
        return image.crop((x1, y1, x2, y2))

    # OCR -> (row, column) grid text assignment

    @staticmethod
    def _bbox_tuple(obj: object) -> tuple[float, float, float, float] | None:
        """Best-effort extraction of (x1, y1, x2, y2) from a Surya object."""
        bbox = getattr(obj, "bbox", None)
        if bbox is None:
            return None
        try:
            x1, y1, x2, y2 = bbox
            return float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _unique_headers(headers: list[str]) -> list[str]:
        """Ensure OCR-derived header strings are unique column labels.

        Duplicate labels (common when several columns OCR as empty or the same
        token) make ``pd.concat`` raise ``InvalidIndexError`` on pandas 2.x.
        """
        seen: dict[str, int] = {}
        out: list[str] = []
        for i, h in enumerate(headers):
            raw = str(h).strip() if h is not None else ""
            base = raw if raw else f"__col{i}"
            if base not in seen:
                seen[base] = 0
                out.append(base)
            else:
                seen[base] += 1
                out.append(f"{base}__dup{seen[base]}")
        return out

    @classmethod
    def _table_to_df(
        cls: type[SuryaRLHFParser],
        table_result: object,
        ocr_result: object,
    ) -> tuple[pd.DataFrame | None, list[str] | None]:
        """Build a (num_rows x num_cols) text matrix from Surya outputs.

        Instead of testing whether an OCR line's centroid falls inside a
        single cell bbox (which silently drops text when the cell
        prediction is even a few pixels off), we snap every OCR line to
        the closest *row* bbox and the closest *column* bbox
        independently.  Row bboxes span the full table width and column
        bboxes span the full table height, so the "closest row + closest
        column" intersection is a very stable target.

        We also split text lines that span more than one column (e.g.,
        Surya detects "2.112722  100.273111" as a single wide line
        covering both Latitude and Longitude) back into their constituent
        columns, distributing whitespace-separated tokens across the
        overlapping columns in left-to-right order.
        """
        rows = list(getattr(table_result, "rows", []) or [])
        cols = list(getattr(table_result, "cols", []) or [])
        text_lines = list(getattr(ocr_result, "text_lines", []) or [])

        if not rows or not cols:
            return None, None

        row_bboxes = [cls._bbox_tuple(r) for r in rows]
        col_bboxes = [cls._bbox_tuple(c) for c in cols]
        row_bboxes = [b for b in row_bboxes if b is not None]
        col_bboxes = [b for b in col_bboxes if b is not None]
        if not row_bboxes or not col_bboxes:
            return None, None

        n_rows = len(row_bboxes)
        n_cols = len(col_bboxes)

        # Sorting by centre coordinates guarantees visual top-to-bottom /
        # left-to-right order when we emit the matrix.
        row_order = sorted(
            range(n_rows),
            key=lambda i: (row_bboxes[i][1] + row_bboxes[i][3]) / 2,
        )
        col_order = sorted(
            range(n_cols),
            key=lambda j: (col_bboxes[j][0] + col_bboxes[j][2]) / 2,
        )
        row_rank = {orig: rank for rank, orig in enumerate(row_order)}
        col_rank = {orig: rank for rank, orig in enumerate(col_order)}

        grid: list[list[list[tuple[float, float, str]]]] = [
            [[] for _ in range(n_cols)] for _ in range(n_rows)
        ]

        for line in text_lines:
            text = _clean_ocr_text(getattr(line, "text", "") or "")
            if not text:
                continue
            lbbox = cls._bbox_tuple(line)
            if lbbox is None:
                continue
            lx1, ly1, lx2, ly2 = lbbox
            cx, cy = (lx1 + lx2) / 2, (ly1 + ly2) / 2
            line_w = max(1.0, lx2 - lx1)

            best_r = None
            for i, (_, ry1, _, ry2) in enumerate(row_bboxes):
                if ry1 <= cy <= ry2:
                    best_r = i
                    break
            if best_r is None:
                best_r = min(
                    range(n_rows),
                    key=lambda i: abs(cy - (row_bboxes[i][1] + row_bboxes[i][3]) / 2),
                )
            r_idx = row_rank[best_r]

            overlaps: list[tuple[int, float]] = []
            for j, (jx1, _, jx2, _) in enumerate(col_bboxes):
                ov = max(0.0, min(lx2, jx2) - max(lx1, jx1))
                if ov / line_w >= _MIN_COL_OVERLAP_FRAC:
                    overlaps.append((j, ov))

            tokens = text.split()
            if (
                len(overlaps) >= _MIN_SPLIT_OVERLAPS
                and len(tokens) >= _MIN_SPLIT_TOKENS
            ):
                overlaps.sort(key=lambda o: col_bboxes[o[0]][0])
                total_ov = sum(ov for _, ov in overlaps) or 1.0
                shares = [
                    max(1, round(len(tokens) * ov / total_ov)) for _, ov in overlaps
                ]
                shares[-1] += len(tokens) - sum(shares)
                i0 = 0
                for (j, _), k in zip(overlaps, shares, strict=False):
                    if k <= 0:
                        continue
                    piece = " ".join(tokens[i0 : i0 + k])
                    if piece:
                        c_idx = col_rank[j]
                        px = col_bboxes[j][0]
                        grid[r_idx][c_idx].append((ly1, px, piece))
                    i0 += k
                continue

            best_c = None
            for j, (jx1, _, jx2, _) in enumerate(col_bboxes):
                if jx1 <= cx <= jx2:
                    best_c = j
                    break
            if best_c is None:
                best_c = min(
                    range(n_cols),
                    key=lambda j: abs(cx - (col_bboxes[j][0] + col_bboxes[j][2]) / 2),
                )
            c_idx = col_rank[best_c]
            grid[r_idx][c_idx].append((ly1, lx1, text))

        matrix: list[list[str]] = [
            [" ".join(t for (_, _, t) in sorted(grid[r][c])) for c in range(n_cols)]
            for r in range(n_rows)
        ]

        # Skip consecutive header rows from the visual top using
        # TableRow.is_header (stable; cell flags can be sparse after merges).
        body_start = 0
        for pos in range(n_rows):
            orig = row_order[pos]
            row_obj = rows[orig] if 0 <= orig < len(rows) else None
            if row_obj is not None and getattr(row_obj, "is_header", False):
                body_start = pos + 1
            else:
                break
        if body_start == 0 and n_rows >= _MIN_ROWS_FOR_BODY:
            body_start = 1

        if not any(any(cell for cell in row) for row in matrix):
            return None, None

        if body_start == 0:
            return pd.DataFrame(matrix), None

        if body_start > 1:
            header = [
                " ".join(
                    str(matrix[r][c]).strip() for r in range(body_start) if matrix[r][c]
                ).strip()
                for c in range(n_cols)
            ]
        else:
            header = [str(h).strip() for h in matrix[0]]
        body = matrix[body_start:]
        header_unique = cls._unique_headers(header)
        return pd.DataFrame(body, columns=header_unique), header_unique

    # RLHF corrections

    def _load_corrections(self, sha: str) -> dict | None:
        """Look up a corrections JSON for this PDF, by key then by sha."""
        if not self.corrections_dir.exists():
            return None

        candidates: list[Path] = []
        if self._key:
            candidates.append(self.corrections_dir / f"{self._key}.json")
        candidates.append(self.corrections_dir / f"{sha}.json")

        for path in candidates:
            if path.exists():
                logger.info("Applying RLHF corrections from %s", path)
                with path.open() as f:
                    return json.load(f)
        return None

    @staticmethod
    def _apply_corrections(corrected: pd.DataFrame, corrections: dict) -> pd.DataFrame:
        """Apply the patch operations described in a corrections JSON."""
        out = corrected.copy()

        rename = corrections.get("column_rename")
        if rename:
            out = out.rename(columns=rename)

        header_override = corrections.get("header_overrides")
        if header_override and len(header_override) == out.shape[1]:
            out.columns = header_override

        for spec in corrections.get("regex_replace", []) or []:
            col = spec.get("column")
            if col and col in out.columns:
                # Work on the non-null subset so NaNs stay NaN rather than
                # becoming the string "nan".
                mask = out[col].notna()
                out.loc[mask, col] = (
                    out.loc[mask, col]
                    .astype(str)
                    .str.replace(
                        spec["pattern"], spec.get("replacement", ""), regex=True
                    )
                )

        for col, pattern in (corrections.get("drop_where") or {}).items():
            if col in out.columns:
                mask = out[col].astype(str).str.match(pattern)
                out = out[~mask].reset_index(drop=True)

        for idx in sorted(corrections.get("drop_rows", []) or [], reverse=True):
            if 0 <= idx < len(out):
                out = out.drop(index=idx).reset_index(drop=True)

        for spec in corrections.get("cell_overrides", []) or []:
            row = spec.get("row")
            col = spec.get("column")
            if col in out.columns and row is not None and 0 <= row < len(out):
                out.loc[row, col] = spec.get("value")

        return out


if __name__ == "__main__":
    # This file is primarily a library module; CLI entry is ``palmwatch parse``.
    print("OK: palmwatch.surya_rlhf_parser loaded.")
    print(
        "Parse PDFs: uv run palmwatch parse --parser SuryaRLHFParser [--pdf-dir DIR] [--filter GLOB]"
    )
