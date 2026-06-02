# RLHF corrections (`SuryaRLHFParser`)

Per-PDF JSON patches applied **after** Surya OCR. The parser loads:

`$DATA_DIR/rlhf_corrections/<company>/<stem>.json`

(e.g. `hershey/2023H2_hershey.json` for `pdfs/hershey/2023H2_hershey.pdf`).

## Quick start

```bash
# 1) Create scaffolds for every PDF on Box (repo: outputs/rlhf_corrections/)
uv run python scripts/scaffold_rlhf_corrections.py

# 2) Copy into DATA_DIR so the parser sees them
uv run python scripts/scaffold_rlhf_corrections.py --sync

# 3) Parse one PDF, open CSV under extracted_tables/, edit its JSON, sync again
uv run palmwatch parse --parser SuryaRLHFParser --filter "hershey/2020H2_hershey"
uv run python scripts/scaffold_rlhf_corrections.py --sync
uv run palmwatch parse --parser SuryaRLHFParser --filter "hershey/2020H2_hershey"
```

## JSON keys (all optional)

| Key | Purpose |
|-----|---------|
| `header_overrides` | Replace final column names (length must match table width) |
| `column_rename` | Map raw OCR headers → `EXPECTED_COLUMNS` names |
| `regex_replace` | Cell cleanup per column (`pattern` / `replacement`) |
| `drop_where` | Drop rows where a column matches a regex |
| `drop_rows` | Drop by 0-based row index |
| `cell_overrides` | Fix individual cells: `{"row": 2, "column": "Latitude", "value": 1.23}` |

See `hershey/2023H2_hershey.json` for a filled example.

## Authoring tips

1. Run Surya **without** corrections first if the JSON does not exist yet (or use an empty scaffold).
2. Compare output to `expected_tables/` or a prior manual extract.
3. Add `column_rename` for header variants; use `drop_where` for repeated header rows OCR’d as data.
4. Hershey PDFs share layout — start from `2023H2_hershey.json` and adjust per year.
5. Other brands (nestle, pepsico, …) need their own files under `<company>/<stem>.json`.
