"""One-command end-to-end ingestion & indexing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import RAW_PDF_DIR
from pipelines.build_index import build_indices
from pipelines.normalize_metrics import build_duckdb
from pipelines.parse_pdfs import parse_all_pdfs


def run_ingestion_pipeline(pdf_dir: Path = RAW_PDF_DIR) -> Dict[str, Any]:
    filings, tables = parse_all_pdfs(pdf_dir)
    db_stats = build_duckdb(filings, tables)
    idx_stats = build_indices(filings)
    return {
        "filings_parsed": len(filings),
        "tables_extracted": len(tables),
        "duckdb": db_stats,
        "index": idx_stats,
    }


if __name__ == "__main__":
    summary = run_ingestion_pipeline()
    print("Pipeline complete:", summary)
