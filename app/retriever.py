"""Hybrid Retrieval Engine: BM25 + FAISS Dense Vector + RRF + Reranker.

Also exposes `plain_vector_search()` so eval/run_eval.py can benchmark
Plain Vector RAG vs. Hybrid RAG (SQL + BM25 + Vector + Reranker) fairly
on the exact same indexed chunks.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sklearn.preprocessing import normalize

from app.config import (
    BM25_INDEX_PATH,
    CHUNKS_PATH,
    DENSE_META_PATH,
    DENSE_PIPELINE_PATH,
    FAISS_INDEX_PATH,
)
from pipelines.build_index import tokenize_finance


STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "was", "were",
    "are", "be", "by", "on", "at", "as", "with", "that", "this", "it", "from",
    "what", "why", "how", "did", "does", "do", "its", "their", "about", "into",
}


class HybridRetriever:
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.bm25 = None
        self.faiss_index = None
        self.dense_pipeline: Dict[str, Any] = {}
        self.dense_meta: Dict[str, Any] = {}
        self._st_model = None
        self.reload()

    def reload(self) -> None:
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError("Index chunks not found. Run pipelines/run_pipeline.py first.")
        self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        with open(BM25_INDEX_PATH, "rb") as fp:
            bm25_obj = pickle.load(fp)
            self.bm25 = bm25_obj["bm25"]
        self.faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(DENSE_PIPELINE_PATH, "rb") as fp:
            self.dense_pipeline = pickle.load(fp)
        if DENSE_META_PATH.exists():
            self.dense_meta = json.loads(DENSE_META_PATH.read_text(encoding="utf-8"))

    def _encode_query(self, query: str) -> np.ndarray:
        mode = self.dense_pipeline.get("mode")
        if mode == "sentence_transformers":
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.dense_pipeline["model"])
            vec = self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vec, dtype=np.float32)

        vectorizer = self.dense_pipeline["vectorizer"]
        svd = self.dense_pipeline.get("svd")
        q_tfidf = vectorizer.transform([query])
        if svd is not None:
            q_dense = svd.transform(q_tfidf)
        else:
            q_dense = q_tfidf.toarray()
        q_dense = normalize(q_dense, norm="l2").astype(np.float32)
        return np.ascontiguousarray(q_dense)

    def _matches_filters(
        self,
        chunk: Dict[str, Any],
        tickers: Optional[List[str]] = None,
        periods: Optional[List[str]] = None,
        section: Optional[str] = None,
    ) -> bool:
        if tickers and chunk.get("ticker") not in tickers:
            return False
        if periods and chunk.get("fiscal_period") not in periods:
            return False
        if section and chunk.get("section", "").lower() != section.lower():
            return False
        return True

    def plain_vector_search(
        self,
        query: str,
        top_k: int = 4,
        tickers: Optional[List[str]] = None,
        periods: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Dense-only FAISS vector baseline (no BM25, no RRF, no reranker)."""
        qvec = self._encode_query(query)
        n_total = len(self.chunks)
        scores, idxs = self.faiss_index.search(qvec, n_total)
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= n_total:
                continue
            ch = self.chunks[int(idx)]
            if not self._matches_filters(ch, tickers=tickers, periods=periods):
                continue
            results.append(
                {
                    **ch,
                    "vector_score": float(score),
                    "bm25_score": 0.0,
                    "rrf_score": 0.0,
                    "rerank_score": float(score),
                    "score": float(score),
                    "retrieval_mode": "plain_vector",
                }
            )
            if len(results) >= top_k:
                break
        return results

    def bm25_search(self, query: str, top_k: int = 12) -> List[tuple[int, float]]:
        tokens = tokenize_finance(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in order]

    def _rerank_score(
        self,
        query: str,
        chunk: Dict[str, Any],
        bm25_score: float,
        vec_score: float,
        rrf_score: float,
        tickers: Optional[List[str]] = None,
        periods: Optional[List[str]] = None,
        section_hint: Optional[str] = None,
    ) -> float:
        """Transparent lexical + metadata + section-aware reranker."""
        q_tokens = [t for t in tokenize_finance(query) if t not in STOPWORDS and len(t) > 1]
        c_tokens = set(tokenize_finance(chunk["embed_text"]))
        overlap = sum(1 for t in set(q_tokens) if t in c_tokens) / max(1, len(set(q_tokens)))

        # Boost exact phrase / bigram matches in body text
        text_low = chunk["text"].lower()
        bigram_hits = 0
        for i in range(len(q_tokens) - 1):
            if f"{q_tokens[i]} {q_tokens[i+1]}" in text_low:
                bigram_hits += 1
        bigram_boost = min(0.25, 0.08 * bigram_hits)

        # Metadata boosts
        ticker_boost = 0.22 if (tickers and chunk.get("ticker") in tickers) else 0.0
        period_boost = 0.22 if (periods and chunk.get("fiscal_period") in periods) else 0.0
        sec_boost = 0.0
        if section_hint:
            if chunk.get("section", "").lower() == section_hint.lower():
                sec_boost = 0.25
        elif re.search(r"\brisk", query, re.I) and chunk.get("section") == "Risk Factors":
            sec_boost = 0.20
        elif re.search(r"\bguidance|outlook|q4", query, re.I) and chunk.get("section") == "Guidance":
            sec_boost = 0.22
        elif re.search(r"\bwhy|driver|drop|margin", query, re.I) and chunk.get("section") == "MD&A":
            sec_boost = 0.20

        # Penalty if query explicitly mentions another ticker/period and chunk doesn't match
        mismatch_pen = 0.0
        if tickers and chunk.get("ticker") not in tickers:
            mismatch_pen += 0.25
        if periods and chunk.get("fiscal_period") not in periods:
            mismatch_pen += 0.20

        # Combined normalized score
        norm_bm25 = min(1.0, bm25_score / 12.0) if bm25_score > 0 else 0.0
        final = (
            0.35 * max(0.0, vec_score)
            + 0.25 * norm_bm25
            + 0.25 * overlap
            + 1.8 * rrf_score
            + bigram_boost
            + ticker_boost
            + period_boost
            + sec_boost
            - mismatch_pen
        )
        return float(round(final, 4))

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        tickers: Optional[List[str]] = None,
        periods: Optional[List[str]] = None,
        section_hint: Optional[str] = None,
        strict_filter: bool = False,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """BM25 + FAISS Dense Vector fused with Reciprocal Rank Fusion + Reranker."""
        n_total = len(self.chunks)
        pool_k = min(n_total, max(18, top_k * 4))

        # 1. Dense vector retrieval
        qvec = self._encode_query(query)
        vec_scores_raw, vec_idxs = self.faiss_index.search(qvec, pool_k)
        vec_score_map: Dict[int, float] = {}
        vec_rank_map: Dict[int, int] = {}
        for rank, (sc, idx) in enumerate(zip(vec_scores_raw[0], vec_idxs[0]), start=1):
            if 0 <= idx < n_total:
                vec_score_map[int(idx)] = float(sc)
                vec_rank_map[int(idx)] = rank

        # 2. BM25 lexical retrieval
        bm25_hits = self.bm25_search(query, top_k=pool_k)
        bm25_score_map: Dict[int, float] = {}
        bm25_rank_map: Dict[int, int] = {}
        for rank, (idx, sc) in enumerate(bm25_hits, start=1):
            bm25_score_map[idx] = sc
            bm25_rank_map[idx] = rank

        # 3. Reciprocal Rank Fusion
        cand_ids = set(vec_rank_map.keys()) | set(bm25_rank_map.keys())
        scored: List[Dict[str, Any]] = []
        for cid in cand_ids:
            ch = self.chunks[cid]
            if strict_filter and not self._matches_filters(ch, tickers=tickers, periods=periods, section=section_hint):
                continue
            rrf = 0.0
            if cid in vec_rank_map:
                rrf += 1.0 / (rrf_k + vec_rank_map[cid])
            if cid in bm25_rank_map:
                rrf += 1.0 / (rrf_k + bm25_rank_map[cid])

            v_sc = vec_score_map.get(cid, 0.0)
            b_sc = bm25_score_map.get(cid, 0.0)
            rr_sc = self._rerank_score(
                query=query,
                chunk=ch,
                bm25_score=b_sc,
                vec_score=v_sc,
                rrf_score=rrf,
                tickers=tickers,
                periods=periods,
                section_hint=section_hint,
            )
            scored.append(
                {
                    **ch,
                    "vector_score": round(v_sc, 4),
                    "bm25_score": round(b_sc, 4),
                    "rrf_score": round(rrf, 5),
                    "rerank_score": rr_sc,
                    "score": rr_sc,
                    "retrieval_mode": "hybrid_bm25_faiss_rrf_rerank",
                }
            )

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]

    def lexical_coverage(self, query: str, chunks: List[Dict[str, Any]]) -> float:
        """Fraction of non-stopword query terms appearing in the retrieved chunks."""
        q_terms = [t for t in tokenize_finance(query) if t not in STOPWORDS and len(t) > 2]
        if not q_terms:
            return 0.0
        blob = " ".join(c["embed_text"].lower() for c in chunks)
        hits = sum(1 for t in set(q_terms) if t in blob)
        return hits / len(set(q_terms))
