"""Financial unit & sign normalization + DuckDB loader.

Standardizes extracted table values across:
- Scale: Billions (B/Bn) -> Millions, Thousands (K) -> Millions, Millions (M/Mn) -> Millions,
         Crores (Cr) preserved as INR_Cr, Percentages (%) preserved as pct
- Currency: USD ($), INR (Rs/INR/₹), EUR (€), GBP (£)
- Sign: Accounting parentheses such as ($185.0M) -> -185.0 and (4.2%) -> -4.2,
        Unicode minus '−' -> '-'
- Metric names: Canonical snake_case keys (revenue, gross_margin_pct, operating_income, etc.)

Persists normalized records into a structured DuckDB database (earnings.duckdb)
alongside raw table audit rows and a `normalization_audit` comparison view.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    DUCKDB_PATH,
    EXTRACTED_TABLES_PATH,
    PARSED_FILINGS_PATH,
    ensure_dirs,
)


QUARTER_COL_RE = re.compile(r"\b(Q[1-4])[\s_\-/]?(20\d{2})\b", re.IGNORECASE)
VALUE_RE = re.compile(
    r"^\s*(?P<neg_open>\()?\s*"
    r"(?P<sign>[+\-\u2212])?\s*"
    r"(?P<curr>US\$|\$|USD|EUR|€|GBP|£|INR|₹|Rs\.?)?\s*"
    r"(?P<sign_after>[+\-\u2212])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>bn|b|billion|billions|mn|m|million|millions|k|thousand|cr|crore|crores|%)?\s*"
    r"(?P<neg_close>\))?\s*$",
    re.IGNORECASE,
)

# Canonical metric mapping (ordered from more specific to less specific)
METRIC_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    ("cloud_platform_revenue", re.compile(r"\bcloud\s+platform\b", re.I), "currency"),
    ("ai_infrastructure_revenue", re.compile(r"\bai\s+infrastructure\b", re.I), "currency"),
    ("professional_services_revenue", re.compile(r"\bprofessional\s+services\b", re.I), "currency"),
    ("ev_division_revenue", re.compile(r"\bev\s+division\b", re.I), "currency"),
    ("hybrid_ice_revenue", re.compile(r"\bhybrid\s*&\s*ice\b", re.I), "currency"),
    ("energy_services_revenue", re.compile(r"\benergy\s*&\s*services\b", re.I), "currency"),
    ("total_segment_revenue", re.compile(r"\btotal\s+segment\s+revenue\b", re.I), "currency"),
    ("cost_of_revenue", re.compile(r"\bcost\s+of\s+(?:revenue|sales|goods)\b|\bcogs\b", re.I), "currency"),
    ("gross_margin_pct", re.compile(r"\bgross\s+margin\b", re.I), "pct"),
    ("gross_profit", re.compile(r"\bgross\s+profit\b", re.I), "currency"),
    ("operating_margin_pct", re.compile(r"\boperating\s+margin\b|\bebit\s+margin\b", re.I), "pct"),
    ("operating_income", re.compile(r"\boperating\s+(?:income|loss|profit)\b|\bebit\b", re.I), "currency"),
    ("net_margin_pct", re.compile(r"\bnet\s+(?:profit\s+)?margin\b", re.I), "pct"),
    ("net_income", re.compile(r"\bnet\s+(?:income|loss|profit|earnings)\b", re.I), "currency"),
    ("rd_expense", re.compile(r"\bresearch\s*(?:&|and)\s*development\b|\br\s*&\s*d\b", re.I), "currency"),
    ("sm_expense", re.compile(r"\bsales\s*(?:&|and)\s*marketing\b|\bs\s*&\s*m\b", re.I), "currency"),
    ("ga_expense", re.compile(r"\bgeneral\s*(?:&|and)\s*administrative\b|\bg\s*&\s*a\b", re.I), "currency"),
    ("eps_diluted", re.compile(r"\bdiluted\s+eps\b|\bearnings\s+per\s+share\b", re.I), "per_share"),
    ("free_cash_flow", re.compile(r"\bfree\s+cash\s+flow\b|\bfcf\b", re.I), "currency"),
    ("capex", re.compile(r"\bcapital\s+expenditure[s]?\b|\bcapex\b", re.I), "currency"),
    ("cash_and_equivalents", re.compile(r"\bcash\s*(?:&|and)\s*(?:cash\s+)?equivalents?\b", re.I), "currency"),
    ("total_debt", re.compile(r"\btotal\s+debt\b", re.I), "currency"),
    ("revenue", re.compile(r"\btotal\s+revenue\b|\brevenue\b|\bnet\s+sales\b", re.I), "currency"),
]


def canonicalize_metric(raw_label: str) -> Tuple[Optional[str], str]:
    clean = re.sub(r"\s+", " ", raw_label).strip()
    if not clean:
        return None, "unknown"
    for key, pat, kind in METRIC_RULES:
        if pat.search(clean):
            return key, kind
    return None, "unknown"


def _normalize_currency(curr_token: Optional[str], unit_hint: str = "") -> str:
    tok = (curr_token or "").upper().replace(".", "")
    hint = (unit_hint or "").upper()
    if tok in ("$", "US$", "USD") or "USD" in hint:
        return "USD"
    if tok in ("₹", "INR", "RS") or "INR" in hint or "RUPEE" in hint or "CRORE" in hint:
        return "INR"
    if tok in ("€", "EUR") or "EUR" in hint:
        return "EUR"
    if tok in ("£", "GBP") or "GBP" in hint:
        return "GBP"
    return "USD"


def parse_financial_value(
    raw_value: str,
    unit_hint: str = "",
    metric_kind: str = "currency",
) -> Optional[Dict[str, Any]]:
    """Parse and normalize a raw financial string into canonical numeric form.

    Examples:
        '$1.20B'      -> {'value': 1200.0, 'unit': 'USD_M', 'currency': 'USD', 'is_negative': False}
        '$1,200.0M'   -> {'value': 1200.0, 'unit': 'USD_M', 'currency': 'USD', 'is_negative': False}
        '($185.0M)'   -> {'value': -185.0, 'unit': 'USD_M', 'currency': 'USD', 'is_negative': True}
        '(4.2%)'      -> {'value': -4.2,   'unit': 'pct',   'currency': 'N/A', 'is_negative': True}
        '($0.48)'     -> {'value': -0.48,  'unit': 'USD_per_share', 'currency': 'USD', 'is_negative': True}
    """
    if raw_value is None:
        return None
    s = str(raw_value).strip()
    if not s or s in ("-", "—", "N/A", "n/a"):
        return None

    m = VALUE_RE.match(s)
    if not m:
        return None

    num_str = m.group("num").replace(",", "")
    try:
        val = float(num_str)
    except ValueError:
        return None

    is_negative = bool(
        (m.group("neg_open") and m.group("neg_close"))
        or (m.group("sign") in ("-", "\u2212"))
        or (m.group("sign_after") in ("-", "\u2212"))
    )

    scale = (m.group("scale") or "").lower()
    hint_low = (unit_hint or "").lower()
    currency = _normalize_currency(m.group("curr"), unit_hint)

    # Determine canonical unit and apply scale conversion to Millions
    if scale == "%" or metric_kind == "pct" or "percent" in hint_low:
        unit = "pct"
        currency = "N/A"
    elif metric_kind == "per_share" or "share" in hint_low or "eps" in hint_low:
        unit = f"{currency}_per_share"
    elif scale in ("b", "bn", "billion", "billions"):
        val *= 1000.0
        unit = f"{currency}_M"
    elif scale in ("m", "mn", "million", "millions"):
        unit = f"{currency}_M"
    elif scale in ("k", "thousand"):
        val /= 1000.0
        unit = f"{currency}_M"
    elif scale in ("cr", "crore", "crores") or "crore" in hint_low:
        unit = "INR_Cr"
        currency = "INR"
    elif "billion" in hint_low:
        val *= 1000.0
        unit = f"{currency}_M"
    elif "million" in hint_low:
        unit = f"{currency}_M"
    else:
        unit = f"{currency}_M" if metric_kind == "currency" else "raw"

    if is_negative:
        val = -abs(val)

    return {
        "value": round(val, 4),
        "unit": unit,
        "currency": currency,
        "is_negative": is_negative,
        "scale_detected": scale or hint_low or "none",
    }


def _detect_table_unit_col(headers: List[str]) -> Optional[int]:
    for idx, h in enumerate(headers):
        if re.search(r"\bunit\b|\bnote\b", h, re.I):
            return idx
    return None


def _extract_period_columns(headers: List[str], default_period: str) -> List[Tuple[int, str]]:
    """Return list of (col_idx, fiscal_period) for numeric value columns."""
    period_cols: List[Tuple[int, str]] = []
    for idx, h in enumerate(headers):
        if idx == 0:
            continue
        m = QUARTER_COL_RE.search(h)
        if m:
            period_cols.append((idx, f"{m.group(1).upper()}-{m.group(2)}"))
    if period_cols:
        return period_cols
    # Fallback for "Reported Value" / "Value" / single value column
    for idx, h in enumerate(headers):
        if idx == 0:
            continue
        if re.search(r"value|amount|reported|actual", h, re.I):
            return [(idx, default_period)]
    if len(headers) >= 2:
        return [(1, default_period)]
    return []


def _split_period(period: str) -> Tuple[str, int]:
    m = QUARTER_COL_RE.search(period)
    if m:
        return m.group(1).upper(), int(m.group(2))
    return "UNKNOWN", 0


def normalize_tables(tables: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    normalized_rows: List[Dict[str, Any]] = []
    raw_audit_rows: List[Dict[str, Any]] = []
    seen_keys = set()

    for tbl in tables:
        headers = tbl.get("headers", [])
        rows = tbl.get("rows", [])
        unit_col = _detect_table_unit_col(headers)
        period_cols = _extract_period_columns(headers, tbl.get("fiscal_period", "UNKNOWN"))

        for r_idx, row in enumerate(rows):
            if not row:
                continue
            raw_label = row[0]
            raw_audit_rows.append(
                {
                    "ticker": tbl["ticker"],
                    "company": tbl["company"],
                    "fiscal_period": tbl["fiscal_period"],
                    "page_no": tbl["page_no"],
                    "table_index": tbl["table_index"],
                    "row_index": r_idx,
                    "raw_label": raw_label,
                    "raw_cells_json": json.dumps(row, ensure_ascii=False),
                    "source_file": tbl["source_file"],
                }
            )

            metric_key, metric_kind = canonicalize_metric(raw_label)
            if not metric_key:
                continue

            unit_hint = row[unit_col] if (unit_col is not None and unit_col < len(row)) else ""
            for col_idx, col_period in period_cols:
                if col_idx >= len(row):
                    continue
                raw_val = row[col_idx]
                parsed = parse_financial_value(raw_val, unit_hint=unit_hint, metric_kind=metric_kind)
                if not parsed:
                    continue
                q_str, fy_int = _split_period(col_period)
                # Deduplicate identical (ticker, period, metric) preferring more detailed table page (page 2+)
                dedup_key = (tbl["ticker"], col_period, metric_key)
                if dedup_key in seen_keys:
                    continue
                # Prefer canonical Income/Segment table (page >= 2) if multiple snapshots exist
                seen_keys.add(dedup_key)
                normalized_rows.append(
                    {
                        "company": tbl["company"],
                        "ticker": tbl["ticker"],
                        "fiscal_period": col_period,
                        "fiscal_quarter": q_str,
                        "fiscal_year": fy_int,
                        "metric": metric_key,
                        "raw_label": raw_label,
                        "raw_value": raw_val,
                        "value": parsed["value"],
                        "unit": parsed["unit"],
                        "currency": parsed["currency"],
                        "is_negative": parsed["is_negative"],
                        "scale_detected": parsed["scale_detected"],
                        "page_no": tbl["page_no"],
                        "source_file": tbl["source_file"],
                        "table_index": tbl["table_index"],
                    }
                )

    return normalized_rows, raw_audit_rows


def _prioritize_detailed_tables(tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Process detailed financial statement tables (page >= 2) before page-1 snapshot."""
    return sorted(
        tables,
        key=lambda t: (0 if t.get("page_no", 1) >= 2 else 1, t.get("source_file", ""), t.get("page_no", 1), t.get("table_index", 0)),
    )


def build_duckdb(
    filings: Optional[List[Dict[str, Any]]] = None,
    tables: Optional[List[Dict[str, Any]]] = None,
    db_path: Path = DUCKDB_PATH,
) -> Dict[str, int]:
    ensure_dirs()
    if filings is None:
        filings = json.loads(PARSED_FILINGS_PATH.read_text(encoding="utf-8"))
    if tables is None:
        tables = json.loads(EXTRACTED_TABLES_PATH.read_text(encoding="utf-8"))

    ordered_tables = _prioritize_detailed_tables(tables)
    norm_rows, raw_rows = normalize_tables(ordered_tables)

    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE filings (
                source_file VARCHAR,
                company VARCHAR,
                ticker VARCHAR,
                fiscal_period VARCHAR,
                fiscal_quarter VARCHAR,
                fiscal_year INTEGER,
                page_count INTEGER,
                table_count INTEGER,
                parser_backend VARCHAR
            )
            """
        )
        for f in filings:
            con.execute(
                "INSERT INTO filings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    f["source_file"],
                    f["company"],
                    f["ticker"],
                    f["fiscal_period"],
                    f["fiscal_quarter"],
                    f["fiscal_year"],
                    f["page_count"],
                    f["table_count"],
                    f["parser_backend"],
                ],
            )

        con.execute(
            """
            CREATE TABLE financial_metrics (
                company VARCHAR,
                ticker VARCHAR,
                fiscal_period VARCHAR,
                fiscal_quarter VARCHAR,
                fiscal_year INTEGER,
                metric VARCHAR,
                raw_label VARCHAR,
                raw_value VARCHAR,
                value DOUBLE,
                unit VARCHAR,
                currency VARCHAR,
                is_negative BOOLEAN,
                scale_detected VARCHAR,
                page_no INTEGER,
                source_file VARCHAR,
                table_index INTEGER
            )
            """
        )
        for r in norm_rows:
            con.execute(
                "INSERT INTO financial_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    r["company"],
                    r["ticker"],
                    r["fiscal_period"],
                    r["fiscal_quarter"],
                    r["fiscal_year"],
                    r["metric"],
                    r["raw_label"],
                    r["raw_value"],
                    r["value"],
                    r["unit"],
                    r["currency"],
                    r["is_negative"],
                    r["scale_detected"],
                    r["page_no"],
                    r["source_file"],
                    r["table_index"],
                ],
            )

        con.execute(
            """
            CREATE TABLE raw_tables (
                ticker VARCHAR,
                company VARCHAR,
                fiscal_period VARCHAR,
                page_no INTEGER,
                table_index INTEGER,
                row_index INTEGER,
                raw_label VARCHAR,
                raw_cells_json VARCHAR,
                source_file VARCHAR
            )
            """
        )
        for rr in raw_rows:
            con.execute(
                "INSERT INTO raw_tables VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    rr["ticker"],
                    rr["company"],
                    rr["fiscal_period"],
                    rr["page_no"],
                    rr["table_index"],
                    rr["row_index"],
                    rr["raw_label"],
                    rr["raw_cells_json"],
                    rr["source_file"],
                ],
            )

        con.execute(
            """
            CREATE VIEW normalization_audit AS
            SELECT
                ticker,
                fiscal_period,
                metric,
                raw_value,
                value AS normalized_value,
                unit AS normalized_unit,
                is_negative,
                scale_detected,
                page_no,
                source_file
            FROM financial_metrics
            ORDER BY ticker, fiscal_year, fiscal_quarter, metric
            """
        )
    finally:
        con.close()

    stats = {
        "filings": len(filings),
        "normalized_metrics": len(norm_rows),
        "raw_table_rows": len(raw_rows),
    }
    print(f"Built DuckDB at {db_path}: {stats}")
    return stats


if __name__ == "__main__":
    build_duckdb()
