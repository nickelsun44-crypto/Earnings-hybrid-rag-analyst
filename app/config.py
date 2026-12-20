"""Central configuration and filesystem paths for Earnings & PDF Hybrid RAG Analyst."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = ROOT / "eval"

PARSED_FILINGS_PATH = PROCESSED_DIR / "parsed_filings.json"
EXTRACTED_TABLES_PATH = PROCESSED_DIR / "extracted_tables.json"
DUCKDB_PATH = PROCESSED_DIR / "earnings.duckdb"

CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_INDEX_PATH = INDEX_DIR / "bm25_index.pkl"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
DENSE_META_PATH = INDEX_DIR / "dense_meta.json"
DENSE_PIPELINE_PATH = INDEX_DIR / "dense_pipeline.pkl"

GOLDEN_QA_PATH = EVAL_DIR / "golden_qa.json"
EVAL_RESULTS_PATH = EVAL_DIR / "results.json"
EVAL_REPORT_PATH = EVAL_DIR / "comparison_report.md"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()

EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()

ABSTENTION_MESSAGE = "Not found in uploaded filings"


def ensure_dirs() -> None:
    for d in (RAW_PDF_DIR, PROCESSED_DIR, INDEX_DIR, EVAL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def active_llm_provider() -> str:
    if OPENAI_API_KEY:
        return f"openai:{OPENAI_MODEL}"
    if GEMINI_API_KEY:
        return f"gemini:{GEMINI_MODEL}"
    return "local-deterministic"
