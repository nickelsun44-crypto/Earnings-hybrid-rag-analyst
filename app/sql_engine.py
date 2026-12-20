"""Read-only DuckDB analytical SQL engine & ratio verification layer.

Guarantees:
- Opens DuckDB strictly in read_only=True mode
- Blocks mutating / unsafe SQL keywords (INSERT, UPDATE, DELETE, DROP, ALTER, etc.)
- Provides structured planners for:
    * Single-metric normalized lookup
    * YoY and QoQ deltas (%, absolute change, bps for margin metrics)
    * Derived financial ratios (Debt-to-Cash, CapEx % of Revenue, FCF Margin)
    * Cross-company comparisons
    * Margin consistency check (Operating Income / Revenue vs Reported Margin)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pandas as pd

from app.config import DUCKDB_PATH
from app.router import QueryPlan


FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
    re.I,
)


def _prev_year_period(period: str) -> Optional[str]:
    m = re.match(r"^(Q[1-4])-(\d{4})$", period)
    if not m:
        return None
    return f"{m.group(1)}-{int(m.group(2)) - 1}"


def _prev_quarter_period(period: str) -> Optional[str]:
    m = re.match(r"^Q([1-4])-(\d{4})$", period)
    if not m:
        return None
    q, y = int(m.group(1)), int(m.group(2))
    if q == 1:
        return f"Q4-{y - 1}"
    return f"Q{q - 1}-{y}"


class ReadOnlySQLEngine:
    def __init__(self, db_path: Path = DUCKDB_PATH):
        self.db_path = db_path

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB database not found at {self.db_path}. Run the ingestion pipeline first."
            )
        return duckdb.connect(str(self.db_path), read_only=True)

    def execute_safe_sql(self, sql: str) -> pd.DataFrame:
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned:
            raise ValueError("Empty SQL query.")
        if FORBIDDEN_SQL_RE.search(cleaned):
            raise PermissionError("Write/DDL SQL statements are blocked in read-only analyst mode.")
        if not re.match(r"^(SELECT|WITH)\b", cleaned, re.I):
            raise PermissionError("Only SELECT / WITH read-only queries are permitted.")
        if ";" in cleaned:
            raise PermissionError("Multiple SQL statements are not allowed.")

        con = self._connect()
        try:
            return con.execute(cleaned).fetchdf()
        finally:
            con.close()

    def get_available_metadata(self) -> Dict[str, Any]:
        con = self._connect()
        try:
            filings = con.execute("SELECT * FROM filings ORDER BY ticker, fiscal_year, fiscal_quarter").fetchdf()
            metrics = [r[0] for r in con.execute("SELECT DISTINCT metric FROM financial_metrics ORDER BY metric").fetchall()]
            tickers = [r[0] for r in con.execute("SELECT DISTINCT ticker FROM filings ORDER BY ticker").fetchall()]
            periods = [r[0] for r in con.execute("SELECT DISTINCT fiscal_period FROM filings ORDER BY fiscal_period").fetchall()]
            return {
                "filings": filings,
                "tickers": tickers,
                "periods": periods,
                "metrics": metrics,
            }
        finally:
            con.close()

    def get_normalization_audit(self, limit: int = 100) -> pd.DataFrame:
        return self.execute_safe_sql(
            f"SELECT * FROM normalization_audit LIMIT {int(limit)}"
        )

    def get_company_timeseries(self, ticker: str, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        safe_ticker = re.sub(r"[^A-Z0-9]", "", ticker.upper())
        where = f"ticker = '{safe_ticker}'"
        if metrics:
            safe_m = ", ".join(f"'{re.sub(r'[^a-z0-9_]', '', m)}'" for m in metrics)
            where += f" AND metric IN ({safe_m})"
        sql = f"""
        SELECT ticker, company, fiscal_period, fiscal_year, fiscal_quarter,
               metric, raw_value, value, unit, is_negative, page_no, source_file
        FROM financial_metrics
        WHERE {where}
        ORDER BY fiscal_year, fiscal_quarter, metric
        """
        return self.execute_safe_sql(sql)

    def run_ratio_checks(self, ticker: Optional[str] = None, period: Optional[str] = None) -> List[Dict[str, Any]]:
        """Verify reported margin percentages against computed (income / revenue * 100)."""
        clauses = []
        if ticker:
            safe_t = re.sub(r"[^A-Z0-9]", "", ticker.upper())
            clauses.append(f"ticker = '{safe_t}'")
        if period:
            safe_p = re.sub(r"[^A-Z0-9-]", "", period.upper())
            clauses.append(f"fiscal_period = '{safe_p}'")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
        SELECT ticker, fiscal_period, metric, value, page_no, source_file
        FROM financial_metrics
        {where}
        ORDER BY ticker, fiscal_period
        """
        df = self.execute_safe_sql(sql)
        if df.empty:
            return []

        checks: List[Dict[str, Any]] = []
        for (t, p), grp in df.groupby(["ticker", "fiscal_period"]):
            vals = dict(zip(grp["metric"], grp["value"]))
            rev = vals.get("revenue")
            if not rev or rev == 0:
                continue
            for num_key, rep_key, label in [
                ("gross_profit", "gross_margin_pct", "Gross Margin"),
                ("operating_income", "operating_margin_pct", "Operating Margin"),
                ("net_income", "net_margin_pct", "Net Margin"),
            ]:
                if num_key in vals and rep_key in vals:
                    computed = (vals[num_key] / rev) * 100.0
                    reported = vals[rep_key]
                    diff = round(abs(computed - reported), 3)
                    checks.append(
                        {
                            "ticker": t,
                            "fiscal_period": p,
                            "ratio": label,
                            "reported_pct": round(reported, 2),
                            "computed_pct": round(computed, 2),
                            "diff_pct": diff,
                            "status": "PASS" if diff <= 0.15 else "CHECK",
                        }
                    )
        return checks

    def execute_plan(self, plan: QueryPlan) -> Dict[str, Any]:
        """Run structured DuckDB analytics tailored to the routed QueryPlan."""
        meta = self.get_available_metadata()
        avail_tickers = meta["tickers"]
        avail_periods = meta["periods"]
        avail_metrics = set(meta["metrics"])

        # Short-circuit if asking for a clearly unavailable metric
        if plan.possible_unavailable_metric and not plan.metrics:
            return {
                "rows": [],
                "computed": [],
                "ratio_checks": [],
                "sql_executed": "-- No matching metric column found in normalized DuckDB table",
                "found": False,
                "unavailable_reason": f"Metric '{plan.possible_unavailable_metric}' is not present in uploaded filings.",
            }

        # Filter requested periods/tickers to those actually in DuckDB
        req_tickers = [t for t in plan.tickers if t in avail_tickers]
        if plan.tickers and not req_tickers:
            return {
                "rows": [],
                "computed": [],
                "ratio_checks": [],
                "sql_executed": "-- Requested ticker not found in filings table",
                "found": False,
                "unavailable_reason": f"Company/ticker {plan.tickers} not found in uploaded filings.",
            }

        # If a specific fiscal period was explicitly requested and doesn't exist anywhere
        req_periods = [p for p in plan.periods if p in avail_periods]
        # Note: Guidance questions about Q4-2025 are handled by RAG, not SQL abstention
        if plan.periods and not req_periods and plan.intent == "SQL":
            return {
                "rows": [],
                "computed": [],
                "ratio_checks": [],
                "sql_executed": "-- Requested fiscal period not found in filings table",
                "found": False,
                "unavailable_reason": f"Fiscal period {plan.periods} not found in uploaded filings.",
            }

        # Choose target metrics
        target_metrics = [m for m in plan.metrics if m in avail_metrics]
        if plan.wants_ratio:
            qlow = plan.question.lower()
            if "debt" in qlow and "cash" in qlow:
                target_metrics = list(dict.fromkeys(target_metrics + ["total_debt", "cash_and_equivalents"]))
            if "capex" in qlow and "revenue" in qlow:
                target_metrics = list(dict.fromkeys(target_metrics + ["capex", "revenue"]))
            if "fcf" in qlow or "free cash flow" in qlow:
                target_metrics = list(dict.fromkeys(target_metrics + ["free_cash_flow", "revenue"]))

        if plan.intent == "HYBRID" and "operating_margin_pct" in target_metrics:
            for extra in ("operating_income", "revenue", "gross_margin_pct", "cost_of_revenue", "rd_expense", "ga_expense"):
                if extra not in target_metrics and extra in avail_metrics:
                    target_metrics.append(extra)
        elif plan.intent == "HYBRID" and "operating_income" in target_metrics:
            for extra in ("operating_margin_pct", "revenue", "gross_margin_pct", "rd_expense"):
                if extra not in target_metrics and extra in avail_metrics:
                    target_metrics.append(extra)

        if not target_metrics:
            # Default snapshot metrics for general numeric/compare queries
            target_metrics = ["revenue", "gross_margin_pct", "operating_income", "operating_margin_pct", "net_income", "eps_diluted"]

        # Build SQL filter clauses
        clauses: List[str] = []
        if req_tickers:
            tlist = ", ".join(f"'{t}'" for t in req_tickers)
            clauses.append(f"ticker IN ({tlist})")
        if target_metrics:
            mlist = ", ".join(f"'{m}'" for m in target_metrics)
            clauses.append(f"metric IN ({mlist})")

        # Include comparison periods when delta / YoY / QoQ is requested
        expanded_periods = list(req_periods)
        if plan.wants_delta or plan.intent == "HYBRID":
            for p in list(req_periods):
                py = _prev_year_period(p)
                pq = _prev_quarter_period(p)
                if py and py in avail_periods and py not in expanded_periods:
                    expanded_periods.append(py)
                if pq and pq in avail_periods and pq not in expanded_periods:
                    expanded_periods.append(pq)

        if expanded_periods and not plan.wants_company_compare:
            plist = ", ".join(f"'{p}'" for p in expanded_periods)
            clauses.append(f"fiscal_period IN ({plist})")
        elif req_periods and plan.wants_company_compare:
            plist = ", ".join(f"'{p}'" for p in req_periods)
            clauses.append(f"fiscal_period IN ({plist})")

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""SELECT ticker, company, fiscal_period, fiscal_year, fiscal_quarter,
       metric, raw_value, value, unit, is_negative, page_no, source_file
FROM financial_metrics
{where_sql}
ORDER BY ticker, fiscal_year, fiscal_quarter, metric"""

        df = self.execute_safe_sql(sql)
        rows = df.to_dict(orient="records")

        # Compute deterministic YoY / QoQ deltas & requested ratios
        computed: List[Dict[str, Any]] = []
        if not df.empty:
            computed.extend(self._compute_deltas(df, req_periods, plan))
            computed.extend(self._compute_ratios(df, plan))

        ratio_checks = self.run_ratio_checks(
            ticker=req_tickers[0] if len(req_tickers) == 1 else None,
            period=req_periods[0] if len(req_periods) == 1 else None,
        )

        return {
            "rows": rows,
            "computed": computed,
            "ratio_checks": ratio_checks,
            "sql_executed": sql,
            "found": len(rows) > 0,
            "unavailable_reason": None if rows else "No matching rows in structured financial database.",
        }

    def _compute_deltas(
        self,
        df: pd.DataFrame,
        focus_periods: List[str],
        plan: QueryPlan,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        # Group by ticker
        for ticker, tgrp in df.groupby("ticker"):
            lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for row in tgrp.to_dict(orient="records"):
                lookup[(row["fiscal_period"], row["metric"])] = row

            periods_sorted = sorted(
                tgrp["fiscal_period"].unique().tolist(),
                key=lambda p: (int(p.split("-")[1]), int(p[1])) if re.match(r"Q[1-4]-\d{4}", p) else (0, 0),
            )
            metrics_in_grp = tgrp["metric"].unique().tolist()

            for p in periods_sorted:
                if focus_periods and p not in focus_periods:
                    continue
                for metric in metrics_in_grp:
                    cur = lookup.get((p, metric))
                    if not cur:
                        continue
                    for kind, prev_p in [("YoY", _prev_year_period(p)), ("QoQ", _prev_quarter_period(p))]:
                        if not prev_p or (prev_p, metric) not in lookup:
                            continue
                        prev = lookup[(prev_p, metric)]
                        diff = cur["value"] - prev["value"]
                        if cur["unit"] == "pct":
                            bps = round(diff * 100.0)
                            results.append(
                                {
                                    "type": f"{kind}_delta",
                                    "ticker": ticker,
                                    "metric": metric,
                                    "current_period": p,
                                    "prior_period": prev_p,
                                    "current_value": round(cur["value"], 2),
                                    "prior_value": round(prev["value"], 2),
                                    "abs_change": round(diff, 2),
                                    "bps_change": int(bps),
                                    "pct_change": None,
                                    "unit": "pct",
                                    "citations": [
                                        f"[{ticker} {p} p.{cur['page_no']}]",
                                        f"[{ticker} {prev_p} p.{prev['page_no']}]",
                                    ],
                                }
                            )
                        else:
                            pct_chg = (diff / abs(prev["value"]) * 100.0) if prev["value"] != 0 else None
                            results.append(
                                {
                                    "type": f"{kind}_delta",
                                    "ticker": ticker,
                                    "metric": metric,
                                    "current_period": p,
                                    "prior_period": prev_p,
                                    "current_value": round(cur["value"], 2),
                                    "prior_value": round(prev["value"], 2),
                                    "abs_change": round(diff, 2),
                                    "bps_change": None,
                                    "pct_change": round(pct_chg, 1) if pct_chg is not None else None,
                                    "unit": cur["unit"],
                                    "citations": [
                                        f"[{ticker} {p} p.{cur['page_no']}]",
                                        f"[{ticker} {prev_p} p.{prev['page_no']}]",
                                    ],
                                }
                            )
        return results

    def _compute_ratios(self, df: pd.DataFrame, plan: QueryPlan) -> List[Dict[str, Any]]:
        if not plan.wants_ratio:
            return []
        qlow = plan.question.lower()
        out: List[Dict[str, Any]] = []
        for (ticker, period), grp in df.groupby(["ticker", "fiscal_period"]):
            vals = {r["metric"]: r for r in grp.to_dict(orient="records")}
            if "debt" in qlow and "cash" in qlow and "total_debt" in vals and "cash_and_equivalents" in vals:
                d = vals["total_debt"]
                c = vals["cash_and_equivalents"]
                if c["value"] != 0:
                    out.append(
                        {
                            "type": "ratio",
                            "ticker": ticker,
                            "fiscal_period": period,
                            "ratio_name": "Debt-to-Cash Ratio",
                            "value": round(d["value"] / c["value"], 2),
                            "unit": "x",
                            "formula": f"{d['value']:.1f} / {c['value']:.1f}",
                            "citations": [f"[{ticker} {period} p.{d['page_no']}]"],
                        }
                    )
            if "capex" in qlow and "revenue" in qlow and "capex" in vals and "revenue" in vals:
                cap = vals["capex"]
                rev = vals["revenue"]
                if rev["value"] != 0:
                    out.append(
                        {
                            "type": "ratio",
                            "ticker": ticker,
                            "fiscal_period": period,
                            "ratio_name": "CapEx % of Revenue",
                            "value": round(cap["value"] / rev["value"] * 100.0, 1),
                            "unit": "pct",
                            "formula": f"({cap['value']:.1f} / {rev['value']:.1f}) * 100",
                            "citations": [f"[{ticker} {period} p.{cap['page_no']}]"],
                        }
                    )
            if ("fcf" in qlow or "free cash flow" in qlow) and "free_cash_flow" in vals and "revenue" in vals:
                fcf = vals["free_cash_flow"]
                rev = vals["revenue"]
                if rev["value"] != 0:
                    out.append(
                        {
                            "type": "ratio",
                            "ticker": ticker,
                            "fiscal_period": period,
                            "ratio_name": "Free Cash Flow Margin",
                            "value": round(fcf["value"] / rev["value"] * 100.0, 1),
                            "unit": "pct",
                            "formula": f"({fcf['value']:.1f} / {rev['value']:.1f}) * 100",
                            "citations": [f"[{ticker} {period} p.{fcf['page_no']}]"],
                        }
                    )
        return out
