"""Citation & Number-Matching Verifier + Abstention Guard.

Validates every synthesized answer against grounded evidence:
1. Citation Validation: Extracts inline citations like `[NCLD Q3-2025 p.2]` and
   checks that every cited `(ticker, period, page_no)` exists in SQL rows or
   retrieved passages.
2. Numeric Cross-Check: Extracts currency/percentage/number claims in the answer,
   normalizes units ($1.20B <-> $1,200.0M) and accounting signs ((4.2%) <-> -4.2%),
   and verifies each number appears in (or derives cleanly from) the evidence pool.
3. Groundedness / Faithfulness Score: Combines citation accuracy and numeric match.
4. Abstention Guard: Checks whether the query asks for unavailable metrics, tickers,
   or ungrounded facts so the system replies "Not found in uploaded filings".
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.config import ABSTENTION_MESSAGE
from pipelines.normalize_metrics import parse_financial_value


CITATION_RE = re.compile(
    r"\[(?P<ticker>[A-Z]{2,8})?\s*(?P<period>Q[1-4]-\d{4}|FY-\d{4})\s+p\.(?P<page>\d+)\]"
)

NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?P<tok>\(?\s*[+\-\u2212]?\s*(?:\$|USD\s*|₹|€|£)?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:bn|b|billion|mn|m|million|k|%|bps)?\s*\)?)",
    re.I,
)


def _extract_normalized_numbers(text: str) -> List[Dict[str, Any]]:
    """Extract numeric tokens ignoring years (2024/2025/2026) and page refs (p.2)."""
    # Strip inline citations, backticked formulas, and period labels so Q3-2025 / p.2 / * 100 aren't flagged
    cleaned = CITATION_RE.sub(" ", text)
    cleaned = re.sub(r"`[^`]*`", " ", cleaned)
    cleaned = re.sub(r"\bQ[1-4][\s\-]?20\d{2}\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\bp\.\d+\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b20\d{2}\b", " ", cleaned)

    extracted: List[Dict[str, Any]] = []
    for m in NUMBER_TOKEN_RE.finditer(cleaned):
        raw = m.group("tok").strip()
        if not raw or not re.search(r"\d", raw):
            continue
        # Ignore bare single-digit list counters like "1." / "2"
        if re.fullmatch(r"\d", raw):
            continue
        # Handle basis points separately
        m_bps = re.fullmatch(r"([+\-\u2212]?\s*\d+(?:\.\d+)?)\s*bps", raw, re.I)
        if m_bps:
            val = float(m_bps.group(1).replace(" ", "").replace("\u2212", "-"))
            extracted.append({"raw": raw, "value": val, "unit": "bps", "abs_val": abs(val)})
            continue

        parsed = parse_financial_value(raw)
        if parsed is None:
            continue
        extracted.append(
            {
                "raw": raw,
                "value": parsed["value"],
                "unit": parsed["unit"],
                "abs_val": abs(parsed["value"]),
            }
        )
    return extracted


def _numbers_match(claim: Dict[str, Any], pool: List[float], tol_rel: float = 0.015, tol_abs: float = 0.25) -> bool:
    cv = claim["value"]
    ca = abs(cv)
    for pv in pool:
        if abs(cv - pv) <= tol_abs:
            return True
        if ca > 0 and abs(ca - abs(pv)) <= tol_abs:
            # Allow sign match via wording like "dropped 450 bps" or "operating loss of $185M"
            return True
        if abs(pv) > 0 and abs(ca - abs(pv)) / abs(pv) <= tol_rel:
            return True
    # Allow B <-> M cross-check just in case a bare unit wasn't scaled
    if claim["unit"] == "USD_M" and ca >= 100:
        scaled = ca / 1000.0
        for pv in pool:
            if abs(scaled - abs(pv)) <= 0.05:
                return True
    # Allow bps <-> percentage points * 100
    if claim["unit"] == "bps":
        pct_pts = ca / 100.0
        for pv in pool:
            if abs(pct_pts - abs(pv)) <= 0.08:
                return True
    return False


def build_evidence_pool(
    sql_result: Dict[str, Any],
    chunks: List[Dict[str, Any]],
) -> Tuple[Set[Tuple[str, str, int]], Set[Tuple[str, int]], List[float]]:
    valid_full: Set[Tuple[str, str, int]] = set()
    valid_partial: Set[Tuple[str, int]] = set()
    num_pool: List[float] = []

    for row in sql_result.get("rows", []):
        t = str(row.get("ticker", "")).upper()
        p = str(row.get("fiscal_period", "")).upper()
        pg = int(row.get("page_no", 0))
        valid_full.add((t, p, pg))
        valid_partial.add((p, pg))
        if isinstance(row.get("value"), (int, float)):
            num_pool.append(float(row["value"]))
            num_pool.append(abs(float(row["value"])))

    for comp in sql_result.get("computed", []):
        for k in ("current_value", "prior_value", "abs_change", "bps_change", "pct_change", "value"):
            v = comp.get(k)
            if isinstance(v, (int, float)):
                num_pool.append(float(v))
                num_pool.append(abs(float(v)))

    for ch in chunks:
        t = str(ch.get("ticker", "")).upper()
        p = str(ch.get("fiscal_period", "")).upper()
        pg = int(ch.get("page_no", 0))
        valid_full.add((t, p, pg))
        valid_partial.add((p, pg))
        for tok in _extract_normalized_numbers(ch.get("text", "")):
            num_pool.append(tok["value"])
            num_pool.append(tok["abs_val"])

    return valid_full, valid_partial, num_pool


def verify_answer(
    answer: str,
    sql_result: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    is_abstention: bool = False,
) -> Dict[str, Any]:
    if is_abstention or ABSTENTION_MESSAGE.lower() in answer.lower():
        return {
            "is_abstention": True,
            "citations_found": 0,
            "citations_valid": 0,
            "citation_accuracy": 1.0,
            "numbers_checked": 0,
            "numbers_matched": 0,
            "numeric_match_rate": 1.0,
            "unverified_numbers": [],
            "invalid_citations": [],
            "groundedness_score": 1.0,
            "status": "ABSTAINED",
        }

    valid_full, valid_partial, num_pool = build_evidence_pool(sql_result, chunks)

    # 1. Verify inline citations
    citations_found = 0
    citations_valid = 0
    invalid_citations: List[str] = []
    for m in CITATION_RE.finditer(answer):
        citations_found += 1
        t = (m.group("ticker") or "").upper()
        p = m.group("period").upper()
        pg = int(m.group("page"))
        if (t and (t, p, pg) in valid_full) or (not t and (p, pg) in valid_partial):
            citations_valid += 1
        else:
            invalid_citations.append(m.group(0))

    citation_accuracy = (citations_valid / citations_found) if citations_found > 0 else 0.0

    # 2. Verify numeric claims
    claims = _extract_normalized_numbers(answer)
    matched = 0
    unverified: List[str] = []
    for c in claims:
        if _numbers_match(c, num_pool):
            matched += 1
        else:
            unverified.append(c["raw"])

    numeric_match_rate = (matched / len(claims)) if claims else 1.0

    # 3. Groundedness score
    if citations_found > 0 and claims:
        groundedness = 0.5 * citation_accuracy + 0.5 * numeric_match_rate
    elif citations_found > 0:
        groundedness = citation_accuracy
    else:
        groundedness = 0.4 * numeric_match_rate

    status = "VERIFIED" if (citation_accuracy >= 0.99 and numeric_match_rate >= 0.9 and citations_found > 0) else (
        "PARTIAL" if groundedness >= 0.7 else "UNVERIFIED"
    )

    return {
        "is_abstention": False,
        "citations_found": citations_found,
        "citations_valid": citations_valid,
        "citation_accuracy": round(citation_accuracy, 3),
        "numbers_checked": len(claims),
        "numbers_matched": matched,
        "numeric_match_rate": round(numeric_match_rate, 3),
        "unverified_numbers": unverified[:10],
        "invalid_citations": invalid_citations,
        "groundedness_score": round(groundedness, 3),
        "status": status,
    }
