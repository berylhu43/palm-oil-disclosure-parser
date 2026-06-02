#!/usr/bin/env python3
"""Create RLHF correction JSON scaffolds for every PDF under DATA_DIR/pdfs.

Repo copies live in ``outputs/rlhf_corrections/`` (git-tracked). Use ``--sync``
to copy into ``$DATA_DIR/rlhf_corrections/`` where ``SuryaRLHFParser`` reads them.

Workflow:
  1. uv run python scripts/scaffold_rlhf_corrections.py
  2. Run Surya on one PDF, inspect CSV, edit the matching JSON
  3. uv run python scripts/scaffold_rlhf_corrections.py --sync
  4. Re-parse: uv run palmwatch parse --parser SuryaRLHFParser --filter "company/file"
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from palmwatch.common import EXPECTED_COLUMNS  # noqa: E402
from palmwatch.io import load_pdfs  # noqa: E402
from palmwatch.settings import DATA_DIR  # noqa: E402

REPO_CORRECTIONS = _REPO / "outputs" / "rlhf_corrections"
HERSHEY_TEMPLATE = REPO_CORRECTIONS / "hershey" / "2023H2_hershey.json"

# Same-brand PDFs often share header quirks; seed Hershey siblings from the worked example.
HERSHEY_FAMILY_STEMS = {
    "2020H1_hershey",
    "2020H2_hershey",
    "2021H2_hershey",
    "2022H1_hershey",
    "2022H2_Hershey",
    "2023H1_hershey",
    "2023H2_hershey",
    "2024H1_hershey",
}


def _base_scaffold(pdf_key: str, *, copy_hershey_rules: bool = False) -> dict:
    if copy_hershey_rules and HERSHEY_TEMPLATE.exists():
        data = json.loads(HERSHEY_TEMPLATE.read_text())
        data.pop("_comment", None)
    else:
        data = {
            "header_overrides": list(EXPECTED_COLUMNS),
            "column_rename": {
                "UML ID No.": "UML ID",
                "UML ID No": "UML ID",
                "Mill company name": "Mill Company Name",
                "State/Province": "Province",
                "State / Province": "Province",
                "RSPO certification": "RSPO Status",
                "Parent company": "Parent Company Name",
                "Group company": "Group Company Name",
            },
            "regex_replace": [
                {"column": "Mill Name", "pattern": "\\s+", "replacement": " "},
                {"column": "Latitude", "pattern": ",", "replacement": "."},
                {"column": "Longitude", "pattern": ",", "replacement": "."},
            ],
            "drop_where": {
                "UML ID": "^(None|HEADER|PAGE|UML ID)$",
                "Mill Name": "^(Mill Name|Name of Mill)$",
            },
            "drop_rows": [],
            "cell_overrides": [],
        }

    data["_comment"] = (
        f"RLHF corrections for {pdf_key}. "
        f"Edit after reviewing Surya output. "
        f'Parse: uv run palmwatch parse --parser SuryaRLHFParser --filter "{pdf_key}"'
    )
    return data


def _pdf_keys() -> list[str]:
    pdfs = load_pdfs(DATA_DIR / "pdfs", glob_filter="*/*")
    return sorted(pdfs.keys())


def scaffold(repo_dir: Path, force: bool) -> tuple[int, int]:
    created = skipped = 0
    for key in _pdf_keys():
        out = repo_dir / f"{key}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not force:
            skipped += 1
            continue
        company, _, stem = key.partition("/")
        use_hershey = company == "hershey" and stem in HERSHEY_FAMILY_STEMS
        payload = _base_scaffold(key, copy_hershey_rules=use_hershey)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        created += 1
    return created, skipped


def sync_to_data_dir(repo_dir: Path, data_dir: Path) -> int:
    if not repo_dir.exists():
        raise SystemExit(f"Missing {repo_dir}; run without --sync first.")
    data_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in repo_dir.rglob("*.json"):
        rel = path.relative_to(repo_dir)
        dest = data_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=REPO_CORRECTIONS,
        help="Where to write JSON files (default: outputs/rlhf_corrections)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing JSON files in repo-dir",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help=f"Copy repo-dir → {DATA_DIR / 'rlhf_corrections'}",
    )
    args = parser.parse_args()

    created, skipped = scaffold(args.repo_dir, args.force)
    print(f"Scaffolded {created} new file(s), skipped {skipped} existing under {args.repo_dir}")

    if args.sync:
        data_rlhf = DATA_DIR / "rlhf_corrections"
        n = sync_to_data_dir(args.repo_dir, data_rlhf)
        print(f"Synced {n} file(s) to {data_rlhf}")


if __name__ == "__main__":
    main()
