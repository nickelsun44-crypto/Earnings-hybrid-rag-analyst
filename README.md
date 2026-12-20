# Earnings & PDF Hybrid RAG Analyst

A dual-storage financial analyst combining **normalized read-only DuckDB SQL** with **section-aware BM25 + FAISS hybrid retrieval**, **citation & number-matching verification**, **exact PDF visual proof**, and a **benchmark suite comparing Plain Vector RAG vs. Hybrid RAG**.

## Architecture

```mermaid
flowchart LR
    PDF["Quarterly PDFs<br/>(SEC 10-K/10-Q/8-K / Releases)"] --> Parse["parse_pdfs.py<br/>(PyMuPDF4LLM + pdfplumber)"]
    Parse --> Norm["normalize_metrics.py<br/>(Unit & Sign Norm → DuckDB)"]
    Parse --> Idx["build_index.py<br/>(Section Chunks → BM25 + FAISS)"]
    Q["User Query"] --> Router["router.py<br/>(SQL / RAG / HYBRID)"]
    Router -->|Numeric / YoY / Ratio| SQL["sql_engine.py<br/>(Read-Only DuckDB)"]
    Router -->|Narrative / Risk / Guidance| Ret["retriever.py<br/>(BM25 + FAISS + RRF + Rerank)"]
    Router -->|Hybrid 'Why'| SQL
    Router -->|Hybrid 'Why'| Ret
    SQL --> Syn["synthesizer.py<br/>(Grounded Synthesis + Citations)"]
    Ret --> Syn
    Syn --> Ver["verifier.py<br/>(Number-Match + Citation + Abstention)"]
    Ver --> UI["ui_streamlit.py<br/>(Chat + Plotly YoY Chart + PDF Highlight)"]
```

## Project Structure

```text
earnings-hybrid-rag/
├── app/
│   ├── config.py                # Paths, env settings, constants
│   ├── ui_streamlit.py          # Chat + PDF page preview + KPI charts + Eval tab
│   ├── router.py                # Intent classification (SQL / RAG / HYBRID)
│   ├── sql_engine.py            # Read-only DuckDB queries, YoY/QoQ & ratio checks
│   ├── retriever.py             # BM25 + FAISS dense vector + RRF + reranker
│   ├── verifier.py              # Number-matching, citation validator & abstention guard
│   ├── synthesizer.py           # Grounded synthesis (offline deterministic + optional LLM)
│   └── pdf_preview.py           # PyMuPDF page renderer with highlight boxes
├── pipelines/
│   ├── parse_pdfs.py            # Table (pdfplumber) & section/Markdown (PyMuPDF4LLM) extraction
│   ├── normalize_metrics.py     # Unit ($B/$M/K/Cr) & accounting sign ((4.2%) → -4.2) normalization
│   ├── build_index.py           # Section-aware chunking + BM25 + FAISS index builder
│   └── run_pipeline.py          # End-to-end ingestion orchestrator
├── eval/
│   ├── golden_qa.json           # 16 test queries (numeric, yoy_ratio, narrative, hybrid, unanswerable)
│   ├── run_eval.py              # Plain Vector RAG vs. Hybrid RAG benchmark
│   ├── results.json             # Generated metrics JSON
│   └── comparison_report.md     # Generated viva-ready Markdown table
├── scripts/
│   └── generate_sample_pdfs.py  # Creates 4 illustrative multi-page quarterly earnings PDFs
├── tests/
│   └── test_pipeline.py         # Automated pytest suite
└── data/raw_pdfs/               # Drop any SEC EDGAR 10-K/10-Q/8-K or earnings PDF here
```

## Quick Start

```powershell
cd earnings-hybrid-rag
pip install -r requirements.txt

# 1. Generate illustrative sample filings (or copy your own SEC/company PDFs to data/raw_pdfs/)
python scripts/generate_sample_pdfs.py

# 2. Run ingestion + normalization + DuckDB + BM25/FAISS indexing
python pipelines/run_pipeline.py

# 3. Run evaluation benchmark (Plain Vector RAG vs. Hybrid RAG)
python eval/run_eval.py

# 4. Run automated tests
pytest -v

# 5. Launch interactive Analyst Workbench
streamlit run app/ui_streamlit.py
```

## 4 Key Differentiators (Viva Highlights)

1. **Unit & Sign Normalization** (`pipelines/normalize_metrics.py`): Automatically converts `$1.20B` ↔ `1,200.0 USD_M` and parenthesized losses like `($185.0M)` → `-185.0`, `(4.2%)` → `-4.2` during table ingestion. Exposed in DuckDB via the `normalization_audit` view.
2. **Abstention / Unanswerable Handling** (`app/verifier.py`, `app/synthesizer.py`): Queries asking for absent metrics (e.g., customer churn, CEO salary) or missing tickers return exact abstention: `"Not found in uploaded filings"`.
3. **Visual Proof** (`app/ui_streamlit.py`, `app/pdf_preview.py`): Every answer is paired with an interactive **Plotly YoY/QoQ revenue & margin chart** AND a live **rendered PDF page snippet** with highlighted evidence boxes.
4. **Baseline Comparison** (`eval/run_eval.py`): Head-to-head benchmark of **Plain Vector RAG** vs. **Hybrid RAG (SQL + BM25 + FAISS + Reranker)** on accuracy, groundedness, citation validity, abstention precision, and p50/p95 latency.

## Optional LLM & Real Filing Datasets

- **Offline by default**: Runs 100% locally with zero API keys required. To enable LLM synthesis, copy `.env.example` to `.env` and set `OPENAI_API_KEY` or `GEMINI_API_KEY`.
- **Optional neural embeddings**: Uncomment `sentence-transformers` in `requirements.txt` and set `EMBEDDING_BACKEND=st` to swap `TF-IDF+SVD` for `all-MiniLM-L6-v2` seamlessly.
- **Public datasets**:
  - **SEC EDGAR** (10-K / 10-Q / 8-K exhibits) — upload directly in the Streamlit sidebar or place in `data/raw_pdfs/`.
  - **Indian listed companies' quarterly investor presentations** (supports `₹` / `INR` / `Crore` detection in `normalize_metrics.py`).
  - **Hugging Face**: `finosfoundation/EarningsCallTranscript` and `TeraflopAI/SEC-EDGAR` (verify license/terms for your split before redistribution).
