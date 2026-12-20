"""Grounded Answer Synthesizer & End-to-End Analyst Pipeline.

Orchestrates:
  Query -> Router (SQL / RAG / HYBRID) -> DuckDB Read-Only Engine + Hybrid Retriever
        -> Grounded Synthesis (Optional OpenAI/Gemini LLM or Deterministic Offline)
        -> Verifier (Citation + Unit-Normalized Numeric Cross-Check + Abstention)

Also supports `mode="plain_vector"` for fair side-by-side baseline comparison.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    ABSTENTION_MESSAGE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    active_llm_provider,
)
from app.retriever import HybridRetriever
from app.router import QueryPlan, route_query
from app.sql_engine import ReadOnlySQLEngine
from app.verifier import verify_answer


METRIC_LABELS: Dict[str, str] = {
    "revenue": "Total Revenue",
    "cost_of_revenue": "Cost of Revenue",
    "gross_profit": "Gross Profit",
    "gross_margin_pct": "Gross Margin",
    "rd_expense": "R&D Expense",
    "sm_expense": "Sales & Marketing",
    "ga_expense": "G&A Expense",
    "operating_income": "Operating Income",
    "operating_margin_pct": "Operating Margin",
    "net_income": "Net Income",
    "net_margin_pct": "Net Margin",
    "eps_diluted": "Diluted EPS",
    "free_cash_flow": "Free Cash Flow",
    "capex": "Capital Expenditures",
    "cash_and_equivalents": "Cash & Equivalents",
    "total_debt": "Total Debt",
    "cloud_platform_revenue": "Cloud Platform Revenue",
    "ai_infrastructure_revenue": "AI Infrastructure Revenue",
    "professional_services_revenue": "Professional Services Revenue",
    "ev_division_revenue": "EV Division Revenue",
    "hybrid_ice_revenue": "Hybrid & ICE Revenue",
    "energy_services_revenue": "Energy & Services Revenue",
    "total_segment_revenue": "Total Segment Revenue",
}


def format_metric_value(val: float, unit: str, prefer_billions: bool = False) -> str:
    neg = val < 0
    av = abs(val)
    if unit == "pct":
        s = f"{av:.1f}%"
        return f"-{s}" if neg else s
    if unit.endswith("_per_share"):
        s = f"${av:.2f}"
        return f"-{s}" if neg else s
    if unit == "USD_M":
        if prefer_billions and av >= 100.0:
            s = f"${av / 1000.0:.2f}B"
        else:
            s = f"${av:,.1f}M"
        return f"-{s}" if neg else s
    if unit == "INR_Cr":
        s = f"₹{av:,.1f} Cr"
        return f"-{s}" if neg else s
    return f"{val:,.2f} {unit}".strip()


def _citation(ticker: str, period: str, page_no: int) -> str:
    return f"[{ticker} {period} p.{page_no}]"


def _select_best_sentences(
    query: str,
    chunks: List[Dict[str, Any]],
    max_sentences: int = 3,
    section_hint: Optional[str] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    q_words = set(re.findall(r"[a-zA-Z0-9%]+", query.lower())) - {
        "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "was", "were",
        "are", "what", "why", "how", "did", "does", "do", "from", "with", "on", "at", "by",
    }
    scored_sents: List[Tuple[float, str, Dict[str, Any]]] = []
    seen = set()
    for rank, ch in enumerate(chunks):
        raw = re.sub(r"\s+", " ", ch["text"]).strip()
        # Split on sentence boundaries while avoiding decimals like $1.2B
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(])", raw)
        sec_bonus = 0.25 if (section_hint and ch.get("section", "").lower() == section_hint.lower()) else 0.0
        for s in parts:
            sclean = s.strip()
            if len(sclean) < 35 or len(sclean) > 650:
                continue
            key = sclean[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            s_words = set(re.findall(r"[a-zA-Z0-9%]+", sclean.lower()))
            overlap = len(q_words & s_words) / max(1, len(q_words))
            bonus = 0.0
            if re.search(r"driver|because|due to|primary|expect|projected|risk|contract|hiring|depreciation|compliance|tariff|pricing", sclean, re.I):
                bonus += 0.14
            score = overlap + 0.25 * max(0.0, ch.get("rerank_score", 0.0)) + bonus + sec_bonus - 0.04 * rank
            scored_sents.append((score, sclean, ch))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    return [(s, ch) for _, s, ch in scored_sents[:max_sentences]]


def _try_llm_synthesis(
    question: str,
    sql_result: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> Optional[str]:
    """Optional grounded LLM synthesis when OPENAI_API_KEY or GEMINI_API_KEY is set."""
    if not OPENAI_API_KEY and not GEMINI_API_KEY:
        return None

    context_parts: List[str] = []
    if sql_result.get("rows"):
        context_parts.append("=== STRUCTURED DUCKDB METRICS (NORMALIZED) ===")
        for r in sql_result["rows"][:25]:
            context_parts.append(
                f"{r['ticker']} | {r['fiscal_period']} | {r['metric']} = {r['value']} {r['unit']} "
                f"(raw: {r['raw_value']}) {_citation(r['ticker'], r['fiscal_period'], r['page_no'])}"
            )
    if sql_result.get("computed"):
        context_parts.append("=== COMPUTED DELTAS / RATIOS ===")
        for c in sql_result["computed"][:15]:
            context_parts.append(str(c))
    if chunks:
        context_parts.append("=== RETRIEVED FILING PASSAGES ===")
        for ch in chunks[:5]:
            context_parts.append(
                f"{_citation(ch['ticker'], ch['fiscal_period'], ch['page_no'])} [{ch['section']}]\n{ch['text'][:1000]}"
            )

    system_prompt = (
        "You are a strict financial analyst assistant. Answer ONLY using the provided DuckDB facts and "
        "filing passages. Include exact inline citations in the format [TICKER Q3-2025 p.2] for every "
        "fact and number. Do NOT invent or extrapolate figures. If the requested metric or answer is not "
        f"supported by the provided context, respond exactly with: {ABSTENTION_MESSAGE}"
    )
    user_prompt = f"Context:\n{chr(10).join(context_parts)}\n\nQuestion: {question}"

    if OPENAI_API_KEY:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return resp.choices[0].message.content
        except Exception:
            return None

    if GEMINI_API_KEY:
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"{system_prompt}\n\n{user_prompt}",
            )
            return resp.text
        except Exception:
            return None

    return None


def _synthesize_deterministic(
    plan: QueryPlan,
    sql_result: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> str:
    """High-precision deterministic grounded synthesizer with exact inline citations."""
    lines: List[str] = []

    rows = sql_result.get("rows", [])
    computed = sql_result.get("computed", [])

    # SQL / Numeric section
    if rows and plan.intent in ("SQL", "HYBRID"):
        if plan.wants_company_compare and len({r["ticker"] for r in rows}) >= 2:
            lines.append("**Cross-Company Financial Comparison (Unit & Sign Normalized):**")
            for r in rows:
                lbl = METRIC_LABELS.get(r["metric"], r["metric"])
                val_str = format_metric_value(r["value"], r["unit"], prefer_billions=plan.wants_billions)
                cite = _citation(r["ticker"], r["fiscal_period"], r["page_no"])
                sign_note = " *(loss)*" if r.get("is_negative") else ""
                lines.append(f"- **{r['ticker']} {r['fiscal_period']} {lbl}:** {val_str}{sign_note} (raw: `{r['raw_value']}`) {cite}")
        else:
            heading = (
                "**Computed Financial Summary (DuckDB Normalized):**"
                if plan.intent == "SQL"
                else "**Quantitative Context (DuckDB Normalized):**"
            )
            lines.append(heading)
            # Prioritize rows matching explicitly requested metrics & focus periods first
            display_rows = sorted(
                rows,
                key=lambda r: (
                    0 if (plan.periods and r["fiscal_period"] in plan.periods) else 1,
                    0 if (plan.metrics and r["metric"] in plan.metrics) else 1,
                    -r.get("fiscal_year", 0),
                    r.get("fiscal_quarter", ""),
                    r.get("metric", ""),
                ),
            )
            if plan.periods:
                focus = [r for r in display_rows if r["fiscal_period"] in plan.periods]
                if focus and plan.intent == "SQL" and not plan.wants_delta:
                    display_rows = focus

            row_cap = 8 if plan.intent == "HYBRID" else 12
            for r in display_rows[:row_cap]:
                lbl = METRIC_LABELS.get(r["metric"], r["metric"])
                val_str = format_metric_value(r["value"], r["unit"], prefer_billions=plan.wants_billions)
                cite = _citation(r["ticker"], r["fiscal_period"], r["page_no"])
                raw_note = ""
                if r["unit"] == "USD_M" and (
                    "B" in str(r["raw_value"]).upper() or r.get("is_negative")
                ):
                    raw_note = f" (normalized from `{r['raw_value']}`)"
                elif r["unit"] == "pct" and r.get("is_negative"):
                    raw_note = f" (normalized from `{r['raw_value']}`)"
                lines.append(f"- **{r['ticker']} {r['fiscal_period']} {lbl}:** {val_str}{raw_note} {cite}")

            # Append computed deltas (YoY / QoQ)
            relevant_deltas = [
                c for c in computed
                if c["type"] in ("YoY_delta", "QoQ_delta")
                and (not plan.wants_yoy or c["type"] == "YoY_delta")
                and (not plan.wants_qoq or c["type"] == "QoQ_delta")
            ]
            if relevant_deltas:
                lines.append("\n**Calculated Period Deltas:**")
                for d in relevant_deltas[:8]:
                    lbl = METRIC_LABELS.get(d["metric"], d["metric"])
                    kind = "YoY" if d["type"] == "YoY_delta" else "QoQ"
                    cites = " ".join(d["citations"])
                    if d["unit"] == "pct":
                        sign = "+" if d["bps_change"] > 0 else ""
                        lines.append(
                            f"- **{d['ticker']} {lbl} ({kind}, {d['prior_period']} → {d['current_period']}):** "
                            f"{d['prior_value']:.1f}% → {d['current_value']:.1f}% "
                            f"({sign}{d['abs_change']:.1f} pp / {sign}{d['bps_change']} bps) {cites}"
                        )
                    else:
                        abs_str = format_metric_value(d["abs_change"], d["unit"])
                        sign = "+" if d["abs_change"] > 0 else ""
                        pct_part = f", {d['pct_change']:+.1f}%" if d.get("pct_change") is not None else ""
                        lines.append(
                            f"- **{d['ticker']} {lbl} ({kind}, {d['prior_period']} → {d['current_period']}):** "
                            f"{format_metric_value(d['prior_value'], d['unit'])} → "
                            f"{format_metric_value(d['current_value'], d['unit'])} "
                            f"({sign}{abs_str}{pct_part}) {cites}"
                        )

            # Append derived ratios
            ratios = [c for c in computed if c["type"] == "ratio"]
            if ratios:
                lines.append("\n**Computed Ratios:**")
                for rt in ratios[:6]:
                    cites = " ".join(rt["citations"])
                    unit_suf = "%" if rt["unit"] == "pct" else rt["unit"]
                    lines.append(
                        f"- **{rt['ticker']} {rt['fiscal_period']} {rt['ratio_name']}:** "
                        f"{rt['value']}{unit_suf} (`{rt['formula']}`) {cites}"
                    )

    # Narrative / RAG evidence section
    if chunks and plan.intent in ("RAG", "HYBRID"):
        best = _select_best_sentences(
            plan.question,
            chunks,
            max_sentences=3 if plan.intent == "HYBRID" else 4,
            section_hint=plan.section_hint,
        )
        if lines:
            lines.append("")
        lines.append(
            "**Management & Filing Commentary (Hybrid Retrieval):**"
            if plan.intent == "HYBRID"
            else "**Grounded Answer from Uploaded Filings:**"
        )
        if best:
            for sent, ch in best:
                cite = _citation(ch["ticker"], ch["fiscal_period"], ch["page_no"])
                lines.append(f"- {sent} *(Section: {ch['section']})* {cite}")
        else:
            top = chunks[0]
            cite = _citation(top["ticker"], top["fiscal_period"], top["page_no"])
            snippet = re.sub(r"\s+", " ", top["text"])[:380]
            lines.append(f"- {snippet}… *(Section: {top['section']})* {cite}")

    # If plain-vector fallback or missing SQL rows produced narrative chunks
    if not lines and chunks:
        top = chunks[0]
        cite = _citation(top["ticker"], top["fiscal_period"], top["page_no"])
        clean_top = re.sub(r"\s+", " ", top["text"])[:420]
        lines.append(f"{clean_top} {cite}")

    return "\n".join(lines).strip()


class EarningsAnalyst:
    def __init__(self):
        self.sql_engine = ReadOnlySQLEngine()
        self.retriever = HybridRetriever()
        self.meta = self.sql_engine.get_available_metadata()

    def reload(self) -> None:
        self.retriever.reload()
        self.meta = self.sql_engine.get_available_metadata()

    def _should_abstain(
        self,
        plan: QueryPlan,
        sql_result: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, Optional[str]]:
        # 1. Explicit unavailable metric (e.g., customer churn, CEO salary, dividends)
        if plan.possible_unavailable_metric:
            term = plan.possible_unavailable_metric.lower()
            blob = " ".join(c["text"].lower() for c in chunks)
            if term not in blob:
                return True, f"Requested metric '{plan.possible_unavailable_metric}' does not appear in any uploaded filing."

        # 2. Unknown ticker explicitly named
        if plan.tickers and not any(t in self.meta["tickers"] for t in plan.tickers):
            return True, f"Ticker(s) {plan.tickers} not found in uploaded filings ({self.meta['tickers']})."

        # 3. Unknown fiscal period for numeric SQL query
        if plan.intent == "SQL" and plan.periods and not sql_result.get("found"):
            return True, sql_result.get("unavailable_reason") or "Requested period not found in filings."

        # 4. Out-of-domain / low coverage check
        cov = self.retriever.lexical_coverage(plan.question, chunks)
        top_score = chunks[0]["rerank_score"] if chunks else 0.0
        if not sql_result.get("found") and (not chunks or (cov < 0.25 and top_score < 0.35)):
            return True, "Insufficient evidence in uploaded filings to answer reliably."

        return False, None

    def answer(
        self,
        question: str,
        mode: str = "hybrid",  # "hybrid" | "plain_vector"
        ticker_filter: Optional[List[str]] = None,
        period_filter: Optional[List[str]] = None,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        if mode == "plain_vector":
            chunks = self.retriever.plain_vector_search(
                question,
                top_k=top_k,
                tickers=ticker_filter or None,
                periods=period_filter or None,
            )
            plan = QueryPlan(
                question=question,
                intent="VECTOR_BASELINE",
                tickers=ticker_filter or [],
                periods=period_filter or [],
                reasoning="Plain dense vector RAG baseline (no SQL, no BM25, no reranker, no abstention guard).",
            )
            sql_result: Dict[str, Any] = {"rows": [], "computed": [], "ratio_checks": [], "sql_executed": "", "found": False}
            if chunks:
                best = _select_best_sentences(question, chunks, max_sentences=3)
                if best:
                    ans = "\n".join(
                        f"- {s} {_citation(ch['ticker'], ch['fiscal_period'], ch['page_no'])}"
                        for s, ch in best
                    )
                else:
                    top = chunks[0]
                    ans = f"{top['text'][:350]} {_citation(top['ticker'], top['fiscal_period'], top['page_no'])}"
            else:
                ans = ABSTENTION_MESSAGE
            verification = verify_answer(ans, sql_result, chunks, is_abstention=(ans == ABSTENTION_MESSAGE))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "question": question,
                "mode": mode,
                "answer": ans,
                "plan": plan.to_dict(),
                "sql_result": sql_result,
                "chunks": chunks,
                "verification": verification,
                "abstained": ans == ABSTENTION_MESSAGE,
                "abstention_reason": None,
                "llm_provider": "local-extractive-baseline",
                "latency_ms": round(latency_ms, 2),
            }

        # Hybrid RAG (Router + DuckDB SQL + BM25 + FAISS Vector + RRF + Reranker + Verifier)
        plan = route_query(question, available_tickers=self.meta["tickers"])
        if ticker_filter and not plan.tickers:
            plan.tickers = ticker_filter
        if period_filter and not plan.periods:
            plan.periods = period_filter

        sql_result = {"rows": [], "computed": [], "ratio_checks": [], "sql_executed": "", "found": False}
        if plan.intent in ("SQL", "HYBRID"):
            sql_result = self.sql_engine.execute_plan(plan)

        chunks: List[Dict[str, Any]] = []
        if plan.intent in ("RAG", "HYBRID") or not sql_result.get("found"):
            chunks = self.retriever.hybrid_search(
                query=question,
                top_k=top_k,
                tickers=plan.tickers or None,
                periods=plan.periods if plan.intent != "RAG" or not re.search(r"q4[\s\-]?2025", question, re.I) else None,
                section_hint=plan.section_hint,
            )

        should_abstain, abstain_reason = self._should_abstain(plan, sql_result, chunks)
        if should_abstain:
            ans = (
                f"{ABSTENTION_MESSAGE}\n\n"
                f"*{abstain_reason}* Available filings cover: "
                f"{', '.join(self.meta['tickers'])} ({', '.join(self.meta['periods'])})."
            )
            verification = verify_answer(ans, sql_result, chunks, is_abstention=True)
            provider = "abstention-guard"
        else:
            llm_ans = _try_llm_synthesis(question, sql_result, chunks)
            if llm_ans:
                ans = llm_ans
                provider = active_llm_provider()
            else:
                ans = _synthesize_deterministic(plan, sql_result, chunks)
                provider = "local-deterministic"
            verification = verify_answer(ans, sql_result, chunks, is_abstention=False)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "question": question,
            "mode": mode,
            "answer": ans,
            "plan": plan.to_dict(),
            "sql_result": sql_result,
            "chunks": chunks,
            "verification": verification,
            "abstained": should_abstain,
            "abstention_reason": abstain_reason,
            "llm_provider": provider,
            "latency_ms": round(latency_ms, 2),
        }
