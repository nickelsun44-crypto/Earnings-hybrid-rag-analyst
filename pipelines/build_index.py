"""Section-aware chunking & dual index builder (BM25 + FAISS Dense Vector).

Creates:
- data/index/chunks.json           Section-aware overlapping chunks with rich metadata
- data/index/bm25_index.pkl        BM25Okapi lexical index
- data/index/faiss.index           FAISS inner-product index (cosine on L2-norm vectors)
- data/index/dense_pipeline.pkl    Fitted TF-IDF + SVD dense encoder (when offline)
- data/index/dense_meta.json       Embedding backend metadata
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    BM25_INDEX_PATH,
    CHUNKS_PATH,
    DENSE_META_PATH,
    DENSE_PIPELINE_PATH,
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    PARSED_FILINGS_PATH,
    ensure_dirs,
)


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[\.\-][a-zA-Z0-9]+)*%?")


def tokenize_finance(text: str) -> List[str]:
    """Finance-aware tokenizer keeping tickers, quarters (q3-2025), and % values intact."""
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    # Add split sub-tokens for hyphenated periods (e.g. q3-2025 -> q3, 2025)
    expanded: List[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok:
            expanded.extend(part for part in tok.split("-") if part)
    return expanded


def _split_text_overlapping(text: str, max_chars: int = 850, overlap_chars: int = 160) -> List[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
    chunks: List[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:].strip()
                current = f"{tail}\n\n{para}".strip() if tail else para
            else:
                # Single very long paragraph: sliding window split
                start = 0
                while start < len(para):
                    end = start + max_chars
                    chunks.append(para[start:end].strip())
                    if end >= len(para):
                        break
                    start = end - overlap_chars
                current = ""
    if current:
        chunks.append(current)
    return chunks


def build_section_chunks(filings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    cid = 0
    for f in filings:
        base_meta = {
            "source_file": f["source_file"],
            "company": f["company"],
            "ticker": f["ticker"],
            "fiscal_period": f["fiscal_period"],
            "fiscal_quarter": f["fiscal_quarter"],
            "fiscal_year": f["fiscal_year"],
        }
        for page in f.get("pages", []):
            pnum = int(page["page_no"])
            sections = page.get("sections", [])
            if not sections and page.get("markdown"):
                sections = [{"section": "General", "text": page["markdown"]}]
            for sec in sections:
                sec_name = sec.get("section", "General")
                sec_text = (sec.get("text") or "").strip()
                if len(sec_text) < 25:
                    continue
                for part in _split_text_overlapping(sec_text):
                    # Prefix a compact metadata header for embedding clarity while keeping raw text clean
                    embed_text = (
                        f"{base_meta['company']} ({base_meta['ticker']}) "
                        f"{base_meta['fiscal_period']} | Section: {sec_name} | Page {pnum}\n{part}"
                    )
                    chunks.append(
                        {
                            "chunk_id": f"{base_meta['ticker']}_{base_meta['fiscal_period']}_p{pnum}_c{cid}",
                            **base_meta,
                            "section": sec_name,
                            "page_no": pnum,
                            "text": part,
                            "embed_text": embed_text,
                        }
                    )
                    cid += 1
    return chunks


def _try_sentence_transformers(texts: List[str]) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    if EMBEDDING_BACKEND == "tfidf_svd":
        return None
    if EMBEDDING_BACKEND == "auto":
        # Only use sentence-transformers if already installed so offline runs never hang downloading
        try:
            import sentence_transformers  # noqa: F401
        except Exception:
            return None
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL)
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)
        return vecs, {"backend": "sentence_transformers", "model": EMBEDDING_MODEL, "dim": int(vecs.shape[1])}
    except Exception:
        return None


def _build_tfidf_svd_embeddings(texts: List[str]) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=8000,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\.\-%]*\b",
    )
    tfidf_mat = vectorizer.fit_transform(texts)
    n_docs, n_feat = tfidf_mat.shape
    n_components = min(64, max(2, n_docs - 1), max(2, n_feat - 1))

    if n_docs >= 4 and n_feat >= 4:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        dense = svd.fit_transform(tfidf_mat)
        # Concatenate raw-scaled SVD + ensure float32 unit vectors
        dense = normalize(dense, norm="l2").astype(np.float32)
        pipeline_obj = {"vectorizer": vectorizer, "svd": svd, "mode": "tfidf_svd"}
    else:
        dense = normalize(tfidf_mat.toarray(), norm="l2").astype(np.float32)
        pipeline_obj = {"vectorizer": vectorizer, "svd": None, "mode": "tfidf_dense"}

    meta = {
        "backend": pipeline_obj["mode"],
        "model": f"TF-IDF(1,2)+TruncatedSVD({dense.shape[1]})" if pipeline_obj["svd"] else "TF-IDF(1,2)",
        "dim": int(dense.shape[1]),
        "num_chunks": len(texts),
    }
    return dense, pipeline_obj, meta


def build_indices(filings: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    ensure_dirs()
    if filings is None:
        filings = json.loads(PARSED_FILINGS_PATH.read_text(encoding="utf-8"))

    chunks = build_section_chunks(filings)
    if not chunks:
        raise ValueError("No text chunks generated from parsed filings.")

    # Save chunks
    CHUNKS_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. BM25 index
    tokenized_corpus = [tokenize_finance(c["embed_text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_INDEX_PATH, "wb") as fp:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, fp)

    # 2. Dense vector index (FAISS)
    texts = [c["embed_text"] for c in chunks]
    st_result = _try_sentence_transformers(texts)
    if st_result is not None:
        vectors, dense_meta = st_result
        dense_meta["num_chunks"] = len(chunks)
        pipeline_obj = {"mode": "sentence_transformers", "model": EMBEDDING_MODEL}
    else:
        vectors, pipeline_obj, dense_meta = _build_tfidf_svd_embeddings(texts)

    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    with open(DENSE_PIPELINE_PATH, "wb") as fp:
        pickle.dump(pipeline_obj, fp)
    DENSE_META_PATH.write_text(json.dumps(dense_meta, indent=2), encoding="utf-8")

    summary = {"chunks": len(chunks), **dense_meta}
    print(f"Built hybrid indices: {summary}")
    return summary


if __name__ == "__main__":
    build_indices()
