"""Intent classification & query planning router (SQL / RAG / HYBRID).

Classifies user questions into:
- SQL:    Numeric lookups, ratios, unit conversions, YoY/QoQ deltas, comparisons
- RAG:    Why, strategy, risk factors, guidance commentary, qualitative narratives
- HYBRID: Combined numeric + causal/narrative (e.g., "Why did operating margin drop in Q3-2025?")

Also extracts structured slots: tickers, fiscal periods, canonical metric hints,
section hints, and comparison flags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


QUARTER_RE = re.compile(r"\b(Q[1-4])[\s_\-/]?(20\d{2})\b", re.IGNORECASE)
YEAR_ONLY_RE = re.compile(r"\b(20\d{2})\b")

TICKER_ALIASES: Dict[str, List[str]] = {
    "NCLD": ["ncld", "novacloud", "nova cloud"],
    "VTXM": ["vtxm", "vertex", "vertex motors", "vertexmotors"],
}

METRIC_KEYWORDS: List[Tuple[str, str]] = [
    ("operating_margin_pct", r"\boperating\s+margin\b|\bebit\s+margin\b"),
    ("gross_margin_pct", r"\bgross\s+margin\b"),
    ("net_margin_pct", r"\bnet\s+(?:profit\s+)?margin\b"),
    ("operating_income", r"\boperating\s+(?:income|loss|profit)\b|\bebit\b"),
    ("gross_profit", r"\bgross\s+profit\b"),
    ("net_income", r"\bnet\s+(?:income|loss|profit|earnings)\b"),
    ("cost_of_revenue", r"\bcost\s+of\s+revenue\b|\bcogs\b"),
    ("rd_expense", r"\br\s*&\s*d\b|\bresearch\s+(?:and|&)\s+development\b"),
    ("sm_expense", r"\bs\s*&\s*m\b|\bsales\s+(?:and|&)\s+marketing\b"),
    ("ga_expense", r"\bg\s*&\s*a\b|\bgeneral\s+(?:and|&)\s+administrative\b"),
    ("eps_diluted", r"\beps\b|\bearnings\s+per\s+share\b"),
    ("free_cash_flow", r"\bfree\s+cash\s+flow\b|\bfcf\b"),
    ("capex", r"\bcapex\b|\bcapital\s+expenditure[s]?\b"),
    ("cash_and_equivalents", r"\bcash\b|\bliquidity\b"),
    ("total_debt", r"\bdebt\b"),
    ("ai_infrastructure_revenue", r"\bai\s+infrastructure\b"),
    ("cloud_platform_revenue", r"\bcloud\s+platform\b"),
    ("professional_services_revenue", r"\bprofessional\s+services\b"),
    ("ev_division_revenue", r"\bev\s+division\b"),
    ("hybrid_ice_revenue", r"\bhybrid\b"),
    ("energy_services_revenue", r"\benergy\s*(?:&|and)\s*services\b"),
    ("revenue", r"\brevenue\b|\bsales\b|\btop[\s\-]line\b"),
]

# Known out-of-scope metrics that indicate likely abstention if absent in DB & text
UNAVAILABLE_METRIC_HINTS = [
    r"\bcustomer\s+churn\b",
    r"\bchurn\s+rate\b",
    r"\bemployee\s+headcount\s+total\b",
    r"\btotal\s+employees\b",
    r"\bdividend\b",
    r"\bshare\s+buyback\b",
    r"\bstock\s+repurchase\b",
    r"\bscope\s+3\b",
    r"\bcarbon\s+emissions\b",
    r"\bceo\s+salary\b",
    r"\bceo\s+compensation\b",
    r"\bmarket\s+share\b",
    r"\baverage\s+selling\s+price\b",
    r"\barpu\b",
]

SECTION_HINTS: List[Tuple[str, str]] = [
    ("Risk Factors", r"\brisk[s]?\b|\bexposure\b|\bheadwind[s]?\b|\bvolatility\b|\btariff[s]?\b|\bregulatory\b"),
    ("Guidance", r"\bguidance\b|\boutlook\b|\bforecast\b|\bexpected?\b|\bnext\s+quarter\b|\brecover\b|\btarget\b|\bq4[\s\-]?2025\b"),
    ("MD&A", r"\bwhy\b|\bdriver[s]?\b|\bcause[d]?\b|\bdrop\b|\bdecline\b|\bfell\b|\bcontract\b|\bincrease\b|\breason\b|\bexplain\b"),
]

SQL_INTENT_RE = re.compile(
    r"\b(how\s+much|what\s+(?:was|is|were)|total|revenue|margin|income|loss|eps|ratio|compare|comparison|"
    r"yoy|year[\s\-]over[\s\-]year|qoq|sequential|delta|growth|change|difference|higher|lower|"
    r"free\s+cash\s+flow|fcf|capex|debt|cash|billions?|millions?|bps|basis\s+points?|percentage|segment)\b",
    re.I,
)
RAG_INTENT_RE = re.compile(
    r"\b(why|explain|reason[s]?|driver[s]?|cause[s]?|strategy|strategic|risk[s]?|factor[s]?|"
    r"guidance|outlook|commentary|management|discuss|plan[s]?|headwind[s]?|mitigat|regulatory|compliance)\b",
    re.I,
)
DELTA_RE = re.compile(r"\b(yoy|year[\s\-]over[\s\-]year|qoq|sequential|growth|change|delta|drop|decline|fell|vs\.?|versus|compare|comparison|basis\s+points?|bps)\b", re.I)
COMPARE_COMPANIES_RE = re.compile(r"\b(compare|versus|vs\.?|both|between)\b", re.I)


@dataclass
class QueryPlan:
    question: str
    intent: str  # "SQL" | "RAG" | "HYBRID"
    tickers: List[str] = field(default_factory=list)
    periods: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)
    section_hint: Optional[str] = None
    wants_delta: bool = False
    wants_yoy: bool = False
    wants_qoq: bool = False
    wants_ratio: bool = False
    wants_company_compare: bool = False
    wants_billions: bool = False
    wants_millions: bool = False
    possible_unavailable_metric: Optional[str] = None
    reasoning: str = ""
    confidence: float = 0.85

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "intent": self.intent,
            "tickers": self.tickers,
            "periods": self.periods,
            "metrics": self.metrics,
            "section_hint": self.section_hint,
            "wants_delta": self.wants_delta,
            "wants_yoy": self.wants_yoy,
            "wants_qoq": self.wants_qoq,
            "wants_ratio": self.wants_ratio,
            "wants_company_compare": self.wants_company_compare,
            "possible_unavailable_metric": self.possible_unavailable_metric,
            "reasoning": self.reasoning,
            "confidence": round(self.confidence, 2),
        }


PAREN_UPPER_TICKER_RE = re.compile(r"\(([A-Z]{2,5})\)")
IGNORED_PAREN_TOKENS = {
    "USD", "INR", "EUR", "GBP", "YOY", "QOQ", "EPS", "FCF", "EBIT", "EBITDA",
    "GAAP", "PDF", "RAG", "SQL", "LLM", "BM25", "SEC", "CEO", "CFO", "COO",
    "MDA", "REV", "PCT", "BPS", "MN", "BN", "FY", "Q1", "Q2", "Q3", "Q4",
    "EV", "AI", "ICE", "EU", "US", "UK",
}


def extract_tickers(question: str, available_tickers: Optional[List[str]] = None) -> List[str]:
    qlow = question.lower()
    found: List[str] = []
    # Check built-in aliases first
    for ticker, aliases in TICKER_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", qlow) for a in aliases):
            found.append(ticker)
    # Check any dynamically uploaded tickers
    if available_tickers:
        for t in available_tickers:
            if t not in found and re.search(rf"\b{re.escape(t.lower())}\b", qlow):
                found.append(t.upper())
    # Detect explicit unknown parenthesized tickers like "Apple (AAPL)" or "Tesla (TSLA)"
    for m in PAREN_UPPER_TICKER_RE.finditer(question):
        cand = m.group(1).upper()
        if cand not in IGNORED_PAREN_TOKENS and cand not in found:
            found.append(cand)
    return found


def extract_periods(question: str) -> List[str]:
    found: List[str] = []
    for m in QUARTER_RE.finditer(question):
        p = f"{m.group(1).upper()}-{m.group(2)}"
        if p not in found:
            found.append(p)
    # Check plain Q3 without year (default to 2025 if present)
    if not found:
        mq = re.search(r"\b(Q[1-4])\b", question, re.I)
        if mq and re.search(r"\b20\d{2}\b", question):
            my = YEAR_ONLY_RE.search(question)
            if my:
                found.append(f"{mq.group(1).upper()}-{my.group(1)}")
        elif mq:
            found.append(f"{mq.group(1).upper()}-2025")
    return found


def extract_metrics(question: str) -> List[str]:
    found: List[str] = []
    for key, pat in METRIC_KEYWORDS:
        if re.search(pat, question, re.I) and key not in found:
            found.append(key)
    # If operating_margin_pct matched, avoid redundant generic 'revenue' unless explicitly asked
    if "revenue" in found and len(found) > 1 and not re.search(r"\brevenue\b|\bsales\b", question, re.I):
        found.remove("revenue")
    return found


def route_query(
    question: str,
    available_tickers: Optional[List[str]] = None,
) -> QueryPlan:
    q = question.strip()
    qlow = q.lower()

    tickers = extract_tickers(q, available_tickers)
    periods = extract_periods(q)
    metrics = extract_metrics(q)

    section_hint: Optional[str] = None
    for sec, pat in SECTION_HINTS:
        if re.search(pat, q, re.I):
            section_hint = sec
            break

    has_sql = bool(SQL_INTENT_RE.search(q)) or bool(metrics)
    has_rag = bool(RAG_INTENT_RE.search(q))
    wants_yoy = bool(re.search(r"\byoy\b|year[\s\-]over[\s\-]year", qlow))
    wants_qoq = bool(re.search(r"\bqoq\b|sequential|prior\s+quarter", qlow))
    wants_delta = bool(DELTA_RE.search(q)) or wants_yoy or wants_qoq
    wants_ratio = bool(re.search(r"\bratio\b|debt[\s\-]to[\s\-]cash|capex[\s\-]to[\s\-]revenue|fcf\s+margin|as\s+a\s+%\s+of|percent\s+of", qlow))
    wants_company_compare = len(tickers) >= 2 or (bool(COMPARE_COMPANIES_RE.search(q)) and "segment" not in qlow and len(periods) <= 1)
    wants_billions = bool(re.search(r"\bin\s+billions?\b|\b\$?bn\b", qlow))
    wants_millions = bool(re.search(r"\bin\s+millions?\b|\b\$?mn\b", qlow))

    # Check if asking for a clearly non-tracked metric
    possible_unavailable: Optional[str] = None
    for pat in UNAVAILABLE_METRIC_HINTS:
        m = re.search(pat, qlow)
        if m:
            possible_unavailable = m.group(0)
            break

    # Intent decision
    is_why_numeric = bool(re.search(r"\b(why|what\s+drove|explain\s+why|reason[s]?\s+for)\b", qlow)) and bool(
        metrics or wants_delta or re.search(r"\b(margin|revenue|income|loss|cash\s+flow|capex|profit)\b", qlow)
    )
    if is_why_numeric or (has_sql and has_rag and not re.search(r"\bguidance\b|\boutlook\b", qlow)):
        # Pure guidance/outlook with a number word like "revenue guidance" is still RAG/HYBRID
        intent = "HYBRID"
        reasoning = "Question combines quantitative financial metric(s) with causal/narrative explanation ('why'/drivers)."
        conf = 0.92
    elif re.search(r"\b(guidance|outlook|forecast|expected?\s+for\s+q4)\b", qlow) and not wants_delta:
        intent = "RAG"
        reasoning = "Question asks for forward-looking management guidance / outlook commentary."
        conf = 0.90
    elif has_rag and not has_sql:
        intent = "RAG"
        reasoning = "Question requests qualitative commentary (risk factors, strategy, or narrative explanation)."
        conf = 0.90
    elif has_rag and section_hint == "Risk Factors":
        intent = "RAG"
        reasoning = "Question targets Risk Factors narrative disclosures."
        conf = 0.91
    elif has_sql:
        intent = "SQL"
        reasoning = "Question asks for structured financial metric(s), ratio, unit-normalized figure, or YoY/QoQ delta."
        conf = 0.91
    else:
        intent = "RAG"
        reasoning = "Defaulting to hybrid document retrieval for open-ended narrative question."
        conf = 0.65

    # Default company heuristic when omitted on NovaCloud-specific queries
    if not tickers and not wants_company_compare:
        # Leave empty so SQL/retriever search across all filings, or prefer NCLD if multiple periods exist
        pass

    return QueryPlan(
        question=q,
        intent=intent,
        tickers=tickers,
        periods=periods,
        metrics=metrics,
        section_hint=section_hint,
        wants_delta=wants_delta,
        wants_yoy=wants_yoy,
        wants_qoq=wants_qoq,
        wants_ratio=wants_ratio,
        wants_company_compare=wants_company_compare,
        wants_billions=wants_billions,
        wants_millions=wants_millions,
        possible_unavailable_metric=possible_unavailable,
        reasoning=reasoning,
        confidence=conf,
    )
