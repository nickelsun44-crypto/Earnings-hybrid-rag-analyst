"""Earnings & PDF Hybrid RAG Analyst — Streamlit Analyst Workbench.

Run with:
    streamlit run app/ui_streamlit.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    DUCKDB_PATH,
    EVAL_RESULTS_PATH,
    RAW_PDF_DIR,
    active_llm_provider,
)
from app.pdf_preview import render_pdf_page_png
from app.synthesizer import EarningsAnalyst
from app.verifier import CITATION_RE
from pipelines.run_pipeline import run_ingestion_pipeline


st.set_page_config(
    page_title="Earnings & PDF Hybrid RAG Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean white / institutional light analyst styling
st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    [data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .badge {
        display: inline-block; padding: 0.18rem 0.6rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 700; margin-right: 0.35rem; letter-spacing: 0.02em;
    }
    .badge-sql { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }
    .badge-rag { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .badge-hybrid { background: #EDE9FE; color: #5B21B6; border: 1px solid #C4B5FD; }
    .badge-abstain { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .badge-vec { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
    .badge-ok { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
    .badge-warn { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .stButton > button { border-radius: 8px; }
    [data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.45rem 0.55rem;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.76rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.28rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DEMO_PROMPTS = [
    ("Hybrid: Margin Drop", "Why did NovaCloud's operating margin drop in Q3-2025?"),
    ("Unit Norm ($B→$M)", "What was NovaCloud's total revenue in Q3-2025 in millions?"),
    ("Sign Norm (Loss)", "Why did Vertex Motors report an operating loss in Q3-2025?"),
    ("YoY Growth", "What was NovaCloud's YoY revenue growth in Q3-2025?"),
    ("Guidance (RAG)", "What is NovaCloud's Q4-2025 revenue and operating margin guidance?"),
    ("Cross-Company", "Compare total revenue and operating margin between NovaCloud (NCLD) and Vertex Motors (VTXM) in Q3-2025."),
    ("Abstention Test", "What was NovaCloud's customer churn rate in Q3-2025?"),
]


@st.cache_resource(show_spinner=False)
def get_analyst() -> EarningsAnalyst:
    return EarningsAnalyst()


def _ensure_ready() -> None:
    if not DUCKDB_PATH.exists():
        with st.spinner("First-time setup: generating sample filings and building hybrid index..."):
            pdfs = list(RAW_PDF_DIR.glob("*.pdf"))
            if not pdfs:
                from scripts.generate_sample_pdfs import generate_all

                generate_all()
            run_ingestion_pipeline(RAW_PDF_DIR)
        st.cache_resource.clear()


def _intent_badge(intent: str, abstained: bool = False) -> str:
    if abstained:
        return '<span class="badge badge-abstain">ABSTAINED</span>'
    mapping = {
        "SQL": "badge-sql",
        "RAG": "badge-rag",
        "HYBRID": "badge-hybrid",
        "VECTOR_BASELINE": "badge-vec",
    }
    cls = mapping.get(intent, "badge-vec")
    return f'<span class="badge {cls}">INTENT: {intent}</span>'


def _status_badge(status: str) -> str:
    if status in ("VERIFIED", "ABSTAINED"):
        return f'<span class="badge badge-ok">{status}</span>'
    return f'<span class="badge badge-warn">{status}</span>'


def _build_kpi_chart(analyst: EarningsAnalyst, ticker: str) -> go.Figure:
    df = analyst.sql_engine.get_company_timeseries(
        ticker,
        metrics=["revenue", "gross_margin_pct", "operating_margin_pct", "operating_income"],
    )
    if df.empty:
        return go.Figure()

    period_order = sorted(
        df["fiscal_period"].unique().tolist(),
        key=lambda p: (int(p.split("-")[1]), int(p[1])) if re.match(r"Q[1-4]-\d{4}", p) else (0, 0),
    )

    rev_df = df[df["metric"] == "revenue"].set_index("fiscal_period").reindex(period_order).reset_index()
    om_df = df[df["metric"] == "operating_margin_pct"].set_index("fiscal_period").reindex(period_order).reset_index()
    gm_df = df[df["metric"] == "gross_margin_pct"].set_index("fiscal_period").reindex(period_order).reset_index()

    fig = go.Figure()
    if not rev_df["value"].isna().all():
        fig.add_trace(
            go.Bar(
                x=rev_df["fiscal_period"],
                y=rev_df["value"],
                name="Revenue ($M)",
                marker_color="#2563EB",
                text=[f"${v:,.0f}M" if pd.notna(v) else "" for v in rev_df["value"]],
                textposition="outside",
                yaxis="y",
            )
        )
    if not om_df["value"].isna().all():
        fig.add_trace(
            go.Scatter(
                x=om_df["fiscal_period"],
                y=om_df["value"],
                name="Operating Margin (%)",
                mode="lines+markers+text",
                line=dict(color="#F59E0B", width=3),
                marker=dict(size=9),
                text=[f"{v:.1f}%" if pd.notna(v) else "" for v in om_df["value"]],
                textposition="top center",
                yaxis="y2",
            )
        )
    if not gm_df["value"].isna().all():
        fig.add_trace(
            go.Scatter(
                x=gm_df["fiscal_period"],
                y=gm_df["value"],
                name="Gross Margin (%)",
                mode="lines+markers",
                line=dict(color="#10B981", width=2, dash="dash"),
                marker=dict(size=7),
                yaxis="y2",
            )
        )

    company_name = df["company"].iloc[0]
    fig.update_layout(
        template="plotly_white",
        title=f"{company_name} ({ticker}) — Revenue & Margin Trend",
        height=310,
        margin=dict(l=20, r=20, t=42, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
        yaxis=dict(title="USD Millions ($M)", rangemode="tozero"),
        yaxis2=dict(title="Margin (%)", overlaying="y", side="right", showgrid=False),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    return fig


def _extract_citation_targets(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect unique (source_file, ticker, period, page_no) cited or retrieved."""
    meta_map = {}
    for row in res.get("sql_result", {}).get("rows", []):
        key = (row["source_file"], int(row["page_no"]))
        meta_map[key] = {
            "source_file": row["source_file"],
            "ticker": row["ticker"],
            "period": row["fiscal_period"],
            "page_no": int(row["page_no"]),
        }
    for ch in res.get("chunks", []):
        key = (ch["source_file"], int(ch["page_no"]))
        meta_map[key] = {
            "source_file": ch["source_file"],
            "ticker": ch["ticker"],
            "period": ch["fiscal_period"],
            "page_no": int(ch["page_no"]),
        }

    # Sort cited pages first
    cited_pairs = set()
    for m in CITATION_RE.finditer(res.get("answer", "")):
        cited_pairs.add((m.group("period").upper(), int(m.group("page"))))

    items = list(meta_map.values())
    items.sort(
        key=lambda x: (0 if (x["period"].upper(), x["page_no"]) in cited_pairs else 1, x["ticker"], x["period"], x["page_no"])
    )
    return items


def _extract_highlight_terms(res: Dict[str, Any]) -> List[str]:
    terms = []
    for row in res.get("sql_result", {}).get("rows", [])[:5]:
        rv = str(row.get("raw_value", "")).strip()
        if rv and len(rv) >= 3:
            terms.append(rv)
    q = res.get("question", "")
    for kw in re.findall(r"\b(?:depreciation|utilization|compliance|leases|battery|lithium|tariff|guidance|operating margin)\b", q, re.I):
        terms.append(kw)
    return list(dict.fromkeys(terms))


def _escape_streamlit_dollars(md_text: str) -> str:
    """Escape literal '$' outside inline code spans so Streamlit doesn't render KaTeX math."""
    parts = re.split(r"(`[^`]*`)", md_text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            out.append(part.replace("$", r"\$"))
    return "".join(out)


def _render_result_details(res: Dict[str, Any], label_prefix: str = "") -> None:
    ver = res["verification"]
    plan = res["plan"]
    st.markdown(
        f"{_intent_badge(plan['intent'], res['abstained'])} "
        f"{_status_badge(ver['status'])} "
        f"<span class='badge badge-vec'>{res['latency_ms']:.1f} ms</span> "
        f"<span class='badge badge-vec'>{res['llm_provider']}</span>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(_escape_streamlit_dollars(res["answer"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Groundedness", f"{ver['groundedness_score']*100:.0f}%")
    c2.metric("Citation Valid", f"{ver['citations_valid']}/{ver['citations_found']}" if ver["citations_found"] else ("Abstained" if ver["is_abstention"] else "0/0"))
    c3.metric("Numeric Match", f"{ver['numbers_matched']}/{ver['numbers_checked']}" if ver["numbers_checked"] else "N/A")
    c4.metric("Latency", f"{res['latency_ms']:.1f} ms")

    if ver.get("unverified_numbers") or ver.get("invalid_citations"):
        st.warning(
            f"Verification notes — Unverified numbers: {ver.get('unverified_numbers', [])} | "
            f"Invalid citations: {ver.get('invalid_citations', [])}"
        )

    with st.expander(f"{label_prefix}Audit Trail: Router Plan, SQL Executed & Retrieved Passages"):
        st.markdown(f"**Router Reasoning:** {plan.get('reasoning', '')}")
        st.json(plan)
        sql_txt = res.get("sql_result", {}).get("sql_executed", "")
        if sql_txt:
            st.markdown("**Read-Only DuckDB SQL:**")
            st.code(sql_txt, language="sql")
        rows = res.get("sql_result", {}).get("rows", [])
        if rows:
            st.markdown("**Normalized DuckDB Rows:**")
            st.dataframe(pd.DataFrame(rows)[["ticker", "fiscal_period", "metric", "raw_value", "value", "unit", "is_negative", "page_no"]], use_container_width=True, hide_index=True)
        rchecks = res.get("sql_result", {}).get("ratio_checks", [])
        if rchecks:
            st.markdown("**Automated Ratio Consistency Checks (`income / revenue` vs Reported):**")
            st.dataframe(pd.DataFrame(rchecks), use_container_width=True, hide_index=True)
        chunks = res.get("chunks", [])
        if chunks:
            st.markdown(f"**Retrieved Evidence Chunks ({len(chunks)}):**")
            for idx, ch in enumerate(chunks, start=1):
                st.markdown(
                    f"**#{idx}** `[{ch['ticker']} {ch['fiscal_period']} p.{ch['page_no']}]` "
                    f"· Section: *{ch['section']}* · Score: `{ch['score']:.3f}` "
                    f"(vec `{ch['vector_score']:.3f}`, bm25 `{ch['bm25_score']:.2f}`, rrf `{ch['rrf_score']:.4f}`)"
                )
                st.caption(ch["text"][:450] + ("…" if len(ch["text"]) > 450 else ""))


def main() -> None:
    _ensure_ready()
    analyst = get_analyst()
    meta = analyst.meta

    # ---------- Sidebar ----------
    with st.sidebar:
        st.markdown("## 📊 Hybrid RAG Analyst")
        st.caption("Earnings Filings & PDF Intelligence · DuckDB + BM25 + FAISS")

        st.markdown("**System Stack**")
        emb_model = analyst.retriever.dense_meta.get("model", "TF-IDF+SVD")
        st.markdown(f"- LLM: `{active_llm_provider()}`")
        st.markdown(f"- Dense Vector: `{emb_model}`")
        st.markdown(f"- Chunks Indexed: `{len(analyst.retriever.chunks)}`")
        st.markdown(f"- Structured DB: `DuckDB (read-only)`")

        st.divider()
        st.markdown("### Retrieval Mode")
        mode_choice = st.radio(
            "Pipeline Mode",
            options=["Hybrid RAG (SQL + BM25 + Vector)", "Plain Vector RAG (Baseline)", "Side-by-Side Compare"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("### Optional Filters")
        sel_tickers = st.multiselect("Company / Ticker", options=meta["tickers"], default=[])
        sel_periods = st.multiselect("Fiscal Period", options=meta["periods"], default=[])

        st.divider()
        st.markdown("### Indexed Filings")
        filings_df = meta["filings"]
        st.dataframe(
            filings_df[["ticker", "fiscal_period", "page_count", "table_count"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Upload New PDF Filing")
        uploaded = st.file_uploader("Upload SEC 10-K/10-Q/8-K or Earnings PDF", type=["pdf"])
        if uploaded is not None:
            if st.button("Ingest & Re-Index Uploaded PDF", use_container_width=True, type="primary"):
                dest = RAW_PDF_DIR / uploaded.name
                dest.write_bytes(uploaded.getbuffer())
                with st.spinner(f"Parsing tables, normalizing metrics & indexing {uploaded.name}..."):
                    summary = run_ingestion_pipeline(RAW_PDF_DIR)
                    st.cache_resource.clear()
                st.success(
                    f"Indexed {summary['filings_parsed']} filings · "
                    f"{summary['duckdb']['normalized_metrics']} metrics · "
                    f"{summary['index']['chunks']} chunks!"
                )
                st.rerun()

    # ---------- Main Header ----------
    st.title("Earnings & PDF Hybrid RAG Analyst")
    st.caption(
        "Dual-storage financial analyst combining **normalized read-only DuckDB SQL** with "
        "**section-aware BM25 + FAISS hybrid retrieval**, **citation & number-matching verification**, "
        "and **exact PDF visual proof**."
    )

    tab_workbench, tab_sql, tab_eval = st.tabs(
        ["💬 Analyst Workbench", "🗄️ Normalized SQL Explorer", "📈 Eval Benchmark (Vector vs Hybrid)"]
    )

    # ==========================================================
    # TAB 1: ANALYST WORKBENCH
    # ==========================================================
    with tab_workbench:
        st.markdown("**Quick Viva / Demo Questions:**")
        pcols = st.columns(len(DEMO_PROMPTS))
        for col, (short_lbl, qtext) in zip(pcols, DEMO_PROMPTS):
            if col.button(short_lbl, use_container_width=True, help=qtext):
                st.session_state["active_question"] = qtext

        default_q = st.session_state.get(
            "active_question",
            "Why did NovaCloud's operating margin drop in Q3-2025?",
        )
        q_col, btn_col = st.columns([5, 1])
        question = q_col.text_input(
            "Ask an earnings question (numeric, YoY delta, guidance, risk factors, why, or out-of-scope):",
            value=default_q,
            key="question_input",
        )
        run_btn = btn_col.button("Analyze", type="primary", use_container_width=True)
        if run_btn:
            st.session_state["active_question"] = question

        active_q = st.session_state.get("active_question", default_q).strip()
        if active_q:
            if mode_choice == "Side-by-Side Compare":
                hyb_res = analyst.answer(
                    active_q,
                    mode="hybrid",
                    ticker_filter=sel_tickers or None,
                    period_filter=sel_periods or None,
                )
                vec_res = analyst.answer(
                    active_q,
                    mode="plain_vector",
                    ticker_filter=sel_tickers or None,
                    period_filter=sel_periods or None,
                )
                lc, rc = st.columns(2)
                with lc:
                    st.subheader("Hybrid RAG (SQL + BM25 + Vector)")
                    _render_result_details(hyb_res, label_prefix="Hybrid · ")
                with rc:
                    st.subheader("Plain Vector RAG (Baseline)")
                    _render_result_details(vec_res, label_prefix="Vector · ")
                primary_res = hyb_res
            else:
                mode_key = "hybrid" if mode_choice.startswith("Hybrid") else "plain_vector"
                primary_res = analyst.answer(
                    active_q,
                    mode=mode_key,
                    ticker_filter=sel_tickers or None,
                    period_filter=sel_periods or None,
                )
                left_col, right_col = st.columns([1.22, 1.0], gap="large")
                with left_col:
                    st.subheader("Grounded Answer & Verification")
                    _render_result_details(primary_res)

                with right_col:
                    st.subheader("Visual Proof")
                    # 1. Plotly YoY/QoQ chart for queried ticker
                    chart_tickers = primary_res["plan"].get("tickers") or sel_tickers or [meta["tickers"][0]]
                    chart_ticker = chart_tickers[0] if chart_tickers[0] in meta["tickers"] else meta["tickers"][0]
                    if len(meta["tickers"]) > 1:
                        chart_ticker = st.selectbox(
                            "Chart Company",
                            options=meta["tickers"],
                            index=meta["tickers"].index(chart_ticker),
                            key="proof_chart_ticker",
                        )
                    fig = _build_kpi_chart(analyst, chart_ticker)
                    st.plotly_chart(fig, use_container_width=True)

                    # 2. Exact PDF Page Snippet Preview with Highlight Boxes
                    targets = _extract_citation_targets(primary_res)
                    if targets:
                        labels = [f"{t['ticker']} {t['period']} — p.{t['page_no']} ({t['source_file']})" for t in targets]
                        sel_idx = st.selectbox(
                            "PDF Page Proof (Highlighted Evidence)",
                            options=list(range(len(targets))),
                            format_func=lambda i: labels[i],
                            key="pdf_page_proof_select",
                        )
                        chosen = targets[sel_idx]
                        hl_terms = _extract_highlight_terms(primary_res)
                        png_bytes = render_pdf_page_png(
                            chosen["source_file"],
                            chosen["page_no"],
                            highlight_terms=hl_terms,
                            dpi=140,
                        )
                        if png_bytes:
                            st.image(
                                png_bytes,
                                caption=f"Source Proof: {chosen['source_file']} (Page {chosen['page_no']})",
                                use_container_width=True,
                            )
                        else:
                            st.info("Original PDF file not found on disk for preview.")
                    else:
                        st.info("No PDF page referenced (abstained or no matching evidence).")

    # ==========================================================
    # TAB 2: NORMALIZED SQL EXPLORER
    # ==========================================================
    with tab_sql:
        st.subheader("Unit & Sign Normalization Audit (`normalization_audit`)")
        st.caption(
            "Every extracted table cell is standardized during ingestion: `$1.20B → 1200.0 USD_M`, "
            "`($185.0M) → -185.0 USD_M`, `(4.2%) → -4.2 pct`."
        )
        audit_df = analyst.sql_engine.get_normalization_audit(limit=200)
        # Highlight normalized examples first
        examples_df = audit_df[
            audit_df["raw_value"].astype(str).str.contains(r"B|\(", regex=True, na=False)
        ]
        if not examples_df.empty:
            st.markdown("**Key Unit & Sign Conversions Detected:**")
            st.dataframe(examples_df, use_container_width=True, hide_index=True)

        st.markdown("**Cross-Company Revenue & Operating Margin Snapshot (Q3-2025):**")
        snap_df = analyst.sql_engine.execute_safe_sql(
            """
            SELECT ticker, fiscal_period, metric, raw_value, value, unit, is_negative
            FROM financial_metrics
            WHERE fiscal_period = 'Q3-2025' AND metric IN ('revenue', 'operating_income', 'gross_profit', 'net_income')
            ORDER BY metric, ticker
            """
        )
        if not snap_df.empty:
            fig_cmp = px.bar(
                snap_df,
                x="metric",
                y="value",
                color="ticker",
                barmode="group",
                text_auto=".1f",
                title="Normalized USD Millions Comparison (Q3-2025 — Note Negative Operating Loss)",
                labels={"value": "Normalized Value (USD Millions)", "metric": "Financial Metric"},
            )
            fig_cmp.update_layout(
                template="plotly_white",
                height=340,
                margin=dict(l=20, r=20, t=42, b=20),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A"),
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown("### Read-Only DuckDB SQL Console")
        default_sql = (
            "SELECT ticker, fiscal_period, metric, raw_value, value, unit, is_negative, page_no\n"
            "FROM financial_metrics\n"
            "WHERE metric IN ('revenue', 'operating_margin_pct')\n"
            "ORDER BY ticker, fiscal_year, fiscal_quarter, metric"
        )
        user_sql = st.text_area("Execute a safe SELECT query:", value=default_sql, height=130)
        if st.button("Run Read-Only Query", type="primary"):
            try:
                out_df = analyst.sql_engine.execute_safe_sql(user_sql)
                st.success(f"Returned {len(out_df)} rows.")
                st.dataframe(out_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Query blocked or failed: {exc}")

        st.markdown("### Automated Ratio Consistency Checks")
        checks = analyst.sql_engine.run_ratio_checks()
        if checks:
            st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)

    # ==========================================================
    # TAB 3: EVALUATION BENCHMARK
    # ==========================================================
    with tab_eval:
        st.subheader("Baseline Comparison: Plain Vector RAG vs. Hybrid RAG")
        st.caption("Evaluated on `eval/golden_qa.json` (16 questions across numeric, YoY/ratio, narrative, hybrid, and unanswerable).")

        if st.button("Re-Run Benchmark Evaluation", type="primary"):
            with st.spinner("Running eval/run_eval.py across all golden QA pairs..."):
                from eval.run_eval import run_benchmark

                summary = run_benchmark()
            st.success("Benchmark updated!")

        if EVAL_RESULTS_PATH.exists():
            summary = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            vec = summary["modes"]["plain_vector"]
            hyb = summary["modes"]["hybrid"]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "Accuracy",
                f"{hyb['overall_fact_accuracy_pct']}%",
                delta=f"{hyb['overall_fact_accuracy_pct'] - vec['overall_fact_accuracy_pct']:+.1f} pp",
            )
            m2.metric(
                "Groundedness",
                f"{hyb['groundedness_pct']}%",
                delta=f"{hyb['groundedness_pct'] - vec['groundedness_pct']:+.1f} pp",
            )
            m3.metric(
                "Citation Valid",
                f"{hyb['citation_accuracy_pct']}%",
                delta=f"{hyb['citation_accuracy_pct'] - vec['citation_accuracy_pct']:+.1f} pp",
            )
            m4.metric(
                "Abstention",
                f"{hyb['abstention_accuracy_pct']}%",
                delta=f"{hyb['abstention_accuracy_pct'] - vec['abstention_accuracy_pct']:+.1f} pp",
            )
            m5.metric(
                "p95 Latency",
                f"{hyb['p95_latency_ms']:.0f} ms",
                delta=f"{hyb['p95_latency_ms'] - vec['p95_latency_ms']:+.0f} ms",
                delta_color="inverse",
            )

            comp_rows = [
                {"Metric": "Overall Fact Accuracy", "Plain Vector RAG": vec["overall_fact_accuracy_pct"], "Hybrid RAG": hyb["overall_fact_accuracy_pct"]},
                {"Metric": "Answerable Accuracy", "Plain Vector RAG": vec["answerable_fact_accuracy_pct"], "Hybrid RAG": hyb["answerable_fact_accuracy_pct"]},
                {"Metric": "Groundedness", "Plain Vector RAG": vec["groundedness_pct"], "Hybrid RAG": hyb["groundedness_pct"]},
                {"Metric": "Citation Validity", "Plain Vector RAG": vec["citation_accuracy_pct"], "Hybrid RAG": hyb["citation_accuracy_pct"]},
                {"Metric": "Expected Source Recall", "Plain Vector RAG": vec["expected_citation_recall_pct"], "Hybrid RAG": hyb["expected_citation_recall_pct"]},
                {"Metric": "Abstention Accuracy", "Plain Vector RAG": vec["abstention_accuracy_pct"], "Hybrid RAG": hyb["abstention_accuracy_pct"]},
            ]
            comp_df = pd.DataFrame(comp_rows)
            melted = comp_df.melt(id_vars="Metric", var_name="System", value_name="Score (%)")
            fig_eval = px.bar(
                melted,
                x="Metric",
                y="Score (%)",
                color="System",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={"Plain Vector RAG": "#94A3B8", "Hybrid RAG": "#4F46E5"},
                title="Plain Vector RAG vs. Hybrid RAG (SQL + BM25 + FAISS + Reranker)",
            )
            fig_eval.update_layout(
                template="plotly_white",
                height=380,
                yaxis_range=[0, 114],
                margin=dict(l=20, r=20, t=64, b=20),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#0F172A"),
            )
            st.plotly_chart(fig_eval, use_container_width=True)

            # Per-category table
            cat_rows = []
            for cat in sorted(hyb["by_category"].keys()):
                vc = vec["by_category"][cat]
                hc = hyb["by_category"][cat]
                cat_rows.append(
                    {
                        "Category": cat,
                        "Questions": hc["count"],
                        "Vector Fact Acc (%)": vc["fact_accuracy"],
                        "Hybrid Fact Acc (%)": hc["fact_accuracy"],
                        "Vector p95 (ms)": vc["p95_latency_ms"],
                        "Hybrid p95 (ms)": hc["p95_latency_ms"],
                    }
                )
            st.markdown("### Per-Category Breakdown")
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

            with st.expander("View Per-Question Results (Hybrid RAG)"):
                st.dataframe(
                    pd.DataFrame(summary["details"]["hybrid"])[
                        ["id", "category", "predicted_intent", "fact_accuracy", "groundedness_score", "citation_accuracy", "abstained", "latency_ms", "question"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("No evaluation results found yet. Click **Re-Run Benchmark Evaluation** above.")


if __name__ == "__main__":
    main()
