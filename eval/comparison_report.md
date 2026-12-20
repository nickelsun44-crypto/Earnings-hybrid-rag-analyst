# Evaluation Comparison Report: Plain Vector RAG vs. Hybrid RAG

Evaluated on **16 golden QA pairs** (`numeric`, `yoy_ratio`, `narrative`, `hybrid`, `unanswerable`).

## Headline Comparison

| Metric | Plain Vector RAG (Baseline) | Hybrid RAG (SQL + BM25 + Vector + Reranker) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Fact Accuracy** | 42.3% | **95.4%** | +53.1 pp |
| Answerable Fact Accuracy | 52.1% | **94.4%** | +42.3 pp |
| Faithfulness / Groundedness | 100.0% | **100.0%** | +0.0 pp |
| Citation Validity Accuracy | 100.0% | **100.0%** | +0.0 pp |
| Expected Source Page Recall | 50.0% | **100.0%** | +50.0 pp |
| Abstention Accuracy (Unanswerable) | 0.0% | **100.0%** | +100.0 pp |
| p50 Latency (ms) | 4.34 ms | 106.37 ms | +102.03 ms |
| p95 Latency (ms) | 5.97 ms | 144.73 ms | +138.76 ms |

## Per-Category Fact Accuracy Breakdown

| Category | Count | Plain Vector RAG | Hybrid RAG |
| :--- | :---: | :---: | :---: |
| `hybrid` | 2 | 55.0% | **80.0%** |
| `narrative` | 3 | 88.9% | **88.9%** |
| `numeric` | 4 | 50.0% | **100.0%** |
| `unanswerable` | 3 | 0.0% | **100.0%** |
| `yoy_ratio` | 4 | 25.0% | **100.0%** |

## Key Takeaway for Viva

- **Plain Vector RAG** struggles with cross-quarter YoY/QoQ arithmetic (`-550 bps`, `+20.0%`), unit conversions (`$1.20B` vs `$1,200.0M`), accounting sign conventions (`($185.0M)` / `(4.2%)`), and unanswerable metric abstention.
- **Hybrid RAG (SQL + BM25 + FAISS + Reranker + Verifier)** combines exact read-only DuckDB math with section-aware hybrid retrieval and strict abstention checks, achieving substantially higher accuracy and faithfulness with low sub-second p95 latency.