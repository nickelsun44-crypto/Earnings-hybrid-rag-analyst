"""Generate realistic, illustrative quarterly earnings release PDFs.

Creates 4 multi-page PDF filings under data/raw_pdfs/ modeled on SEC 10-Q /
earnings-release layouts, intentionally mixing unit formats ($1.20B vs $1,200.0M)
and parenthesized negative accounting notation (($185.0M), (4.2%)) so unit & sign
normalization, multi-column table parsing, hybrid retrieval, and PDF page visual
proof can be verified end-to-end out of the box.

NOTE: All figures are illustrative synthetic data created for demonstration and
evaluation. You can drop any real SEC EDGAR 10-K/10-Q/8-K PDF into data/raw_pdfs/
or upload it directly in the Streamlit UI.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = ROOT / "data" / "raw_pdfs"


FILINGS: List[Dict[str, Any]] = [
    {
        "filename": "NovaCloud_Q3_2024_Earnings.pdf",
        "company": "NovaCloud Inc.",
        "ticker": "NCLD",
        "quarter": "Q3-2024",
        "period_end": "September 30, 2024",
        "headline": "NovaCloud Reports Q3-2024 Revenue of $1.00B and 19.0% Operating Margin",
        "subtitle": "Illustrative Quarterly Earnings Release (Modeled on SEC 10-Q / 8-K Exhibit Format)",
        "executive_summary": [
            "NovaCloud Inc. (NASDAQ: NCLD) delivered Q3-2024 total revenue of $1.00B ($1,000.0M), supported by resilient enterprise Cloud Platform adoption and expanding early-stage AI Infrastructure workloads.",
            "Gross profit reached $710.0M, representing a 71.0% gross margin, while disciplined operating expense management produced operating income of $190.0M (19.0% operating margin) and net income of $154.0M ($0.62 diluted EPS).",
            "Free cash flow totaled $168.0M after $112.0M in capital expenditures, leaving NovaCloud with $2,450.0M in cash and cash equivalents and $920.0M in total debt."
        ],
        "income_table": [
            ["Metric", "Q3-2024", "Unit Note"],
            ["Total Revenue", "$1.00B", "USD Billions"],
            ["Cost of Revenue", "$290.0M", "USD Millions"],
            ["Gross Profit", "$710.0M", "USD Millions"],
            ["Gross Margin", "71.0%", "Percent"],
            ["Research & Development", "$210.0M", "USD Millions"],
            ["Sales & Marketing", "$225.0M", "USD Millions"],
            ["General & Administrative", "$85.0M", "USD Millions"],
            ["Operating Income", "$190.0M", "USD Millions"],
            ["Operating Margin", "19.0%", "Percent"],
            ["Net Income", "$154.0M", "USD Millions"],
            ["Net Margin", "15.4%", "Percent"],
            ["Diluted EPS", "$0.62", "USD / Share"],
            ["Free Cash Flow", "$168.0M", "USD Millions"],
            ["Capital Expenditures", "$112.0M", "USD Millions"],
            ["Cash & Equivalents", "$2,450.0M", "USD Millions"],
            ["Total Debt", "$920.0M", "USD Millions"],
        ],
        "segment_table": [
            ["Segment", "Q3-2024", "Share of Total"],
            ["Cloud Platform Revenue", "$620.0M", "62.0%"],
            ["AI Infrastructure Revenue", "$240.0M", "24.0%"],
            ["Professional Services Revenue", "$140.0M", "14.0%"],
            ["Total Segment Revenue", "$1,000.0M", "100.0%"],
        ],
        "mda": [
            "Cloud Platform remained the primary revenue anchor in Q3-2024, contributing $620.0M on strong net dollar retention of 118%. Enterprise customers consolidated legacy database and observability workloads onto NovaCloud's managed platform.",
            "AI Infrastructure generated $240.0M, driven by managed inference endpoints and dedicated GPU training reservations. Existing cluster capacity operated at 81% average utilization, sustaining a healthy 71.0% consolidated gross margin.",
            "Operating expenses totaled $520.0M, including $210.0M in R&D focused on distributed storage optimization and $225.0M in Sales & Marketing to expand mid-market coverage in North America and EMEA."
        ],
        "risk_factors": [
            "Compute Hardware Supply Risk: Extended lead times for next-generation GPU accelerators could constrain AI Infrastructure capacity expansion or elevate third-party cloud leasing costs in fiscal 2025.",
            "Data Residency & Regulatory Compliance: Evolving European Union AI Act and sovereign cloud requirements may necessitate incremental capital and legal compliance investments.",
            "Customer Concentration & Usage Variability: Consumption-based pricing introduces quarter-to-quarter revenue volatility if enterprise customers optimize compute utilization during macro slowdowns."
        ],
        "guidance": [
            "For fiscal 2025, management plans to accelerate GPU cluster investments to capture multi-year enterprise AI contracts, acknowledging potential near-term gross margin headwinds during initial cluster ramp periods.",
            "Long-term target operating margin remains 20.0% to 22.0% once newly deployed AI infrastructure reaches steady-state utilization above 75%."
        ],
    },
    {
        "filename": "NovaCloud_Q2_2025_Earnings.pdf",
        "company": "NovaCloud Inc.",
        "ticker": "NCLD",
        "quarter": "Q2-2025",
        "period_end": "June 30, 2025",
        "headline": "NovaCloud Delivers Q2-2025 Revenue of $1,140.0M and 20.0% Operating Margin",
        "subtitle": "Illustrative Quarterly Earnings Release (Modeled on SEC 10-Q / 8-K Exhibit Format)",
        "executive_summary": [
            "NovaCloud Inc. (NASDAQ: NCLD) reported Q2-2025 revenue of $1,140.0M, with continued momentum in both Cloud Platform ($705.0M) and AI Infrastructure ($295.0M).",
            "Operating income rose to $228.0M, reflecting a 20.0% operating margin, supported by 70.0% gross margin ($798.0M gross profit) and strong sales efficiency prior to the planned Q3-2025 GPU cluster activation wave.",
            "Net income reached $186.0M ($0.74 diluted EPS) and free cash flow was $195.0M after $165.0M in CapEx. Cash & equivalents ended the quarter at $2,610.0M against $905.0M in total debt."
        ],
        "income_table": [
            ["Metric", "Q2-2025", "Unit Note"],
            ["Total Revenue", "$1,140.0M", "USD Millions"],
            ["Cost of Revenue", "$342.0M", "USD Millions"],
            ["Gross Profit", "$798.0M", "USD Millions"],
            ["Gross Margin", "70.0%", "Percent"],
            ["Research & Development", "$238.0M", "USD Millions"],
            ["Sales & Marketing", "$242.0M", "USD Millions"],
            ["General & Administrative", "$90.0M", "USD Millions"],
            ["Operating Income", "$228.0M", "USD Millions"],
            ["Operating Margin", "20.0%", "Percent"],
            ["Net Income", "$186.0M", "USD Millions"],
            ["Net Margin", "16.3%", "Percent"],
            ["Diluted EPS", "$0.74", "USD / Share"],
            ["Free Cash Flow", "$195.0M", "USD Millions"],
            ["Capital Expenditures", "$165.0M", "USD Millions"],
            ["Cash & Equivalents", "$2,610.0M", "USD Millions"],
            ["Total Debt", "$905.0M", "USD Millions"],
        ],
        "segment_table": [
            ["Segment", "Q2-2025", "Share of Total"],
            ["Cloud Platform Revenue", "$705.0M", "61.8%"],
            ["AI Infrastructure Revenue", "$295.0M", "25.9%"],
            ["Professional Services Revenue", "$140.0M", "12.3%"],
            ["Total Segment Revenue", "$1,140.0M", "100.0%"],
        ],
        "mda": [
            "Sequential revenue expansion in Q2-2025 was led by AI Infrastructure, which climbed to $295.0M as enterprise customers transitioned pilot RAG and agentic workloads into production.",
            "Gross margin eased modestly to 70.0% from historical 71.0% levels due to initial staging costs for new H200 data center halls scheduled to enter commercial depreciation in Q3-2025.",
            "Operating margin reached 20.0% ($228.0M operating income), benefiting from disciplined G&A spending of $90.0M and high utilization across legacy compute regions."
        ],
        "risk_factors": [
            "Margin Compression from Infrastructure Ramp: Bringing large-scale GPU clusters online before customer workloads fully ramp will increase depreciation and power costs in Q3-2025.",
            "Talent Competition for AI Engineers: Aggressive hiring across AI systems engineering may increase R&D compensation expense faster than near-term revenue growth.",
            "Foreign Exchange & Sovereign Hosting: Expanding European enterprise operations exposes operating expenses to regional regulatory compliance audits and hosting mandates."
        ],
        "guidance": [
            "Management guided Q3-2025 revenue to approximately $1.18B to $1.21B, while flagging temporary operating margin compression in Q3-2025 due to new GPU depreciation, third-party capacity leases, and expanded AI engineering headcount.",
            "Full-year capital expenditures are expected to remain elevated to support committed enterprise AI Infrastructure backlog."
        ],
    },
    {
        "filename": "NovaCloud_Q3_2025_Earnings.pdf",
        "company": "NovaCloud Inc.",
        "ticker": "NCLD",
        "quarter": "Q3-2025",
        "period_end": "September 30, 2025",
        "headline": "NovaCloud Q3-2025 Revenue Hits $1.20B (+20.0% YoY); Operating Margin at 14.5% Amid AI Ramp",
        "subtitle": "Illustrative Quarterly Earnings Release (Modeled on SEC 10-Q / 8-K Exhibit Format)",
        "executive_summary": [
            "NovaCloud Inc. (NASDAQ: NCLD) achieved Q3-2025 total revenue of $1.20B ($1,200.0M), up 20.0% year-over-year from $1.00B in Q3-2024 and up 5.3% sequentially from $1,140.0M in Q2-2025.",
            "Gross profit increased to $804.0M (67.0% gross margin, down 400 bps YoY). However, operating income declined to $174.0M, resulting in a 14.5% operating margin — down 450 bps YoY from 19.0% in Q3-2024 and down 550 bps QoQ from 20.0% in Q2-2025.",
            "Net income totaled $144.0M (12.0% net margin, $0.58 diluted EPS). Free cash flow was $118.0M reflecting front-loaded GPU capital expenditures of $248.0M (+121.4% YoY). Cash & equivalents stood at $2,540.0M with $900.0M total debt."
        ],
        "income_table": [
            ["Metric", "Q3-2025", "Unit Note"],
            ["Total Revenue", "$1.20B", "USD Billions"],
            ["Cost of Revenue", "$396.0M", "USD Millions"],
            ["Gross Profit", "$804.0M", "USD Millions"],
            ["Gross Margin", "67.0%", "Percent"],
            ["Research & Development", "$264.0M", "USD Millions"],
            ["Sales & Marketing", "$262.0M", "USD Millions"],
            ["General & Administrative", "$104.0M", "USD Millions"],
            ["Operating Income", "$174.0M", "USD Millions"],
            ["Operating Margin", "14.5%", "Percent"],
            ["Net Income", "$144.0M", "USD Millions"],
            ["Net Margin", "12.0%", "Percent"],
            ["Diluted EPS", "$0.58", "USD / Share"],
            ["Free Cash Flow", "$118.0M", "USD Millions"],
            ["Capital Expenditures", "$248.0M", "USD Millions"],
            ["Cash & Equivalents", "$2,540.0M", "USD Millions"],
            ["Total Debt", "$900.0M", "USD Millions"],
        ],
        "segment_table": [
            ["Segment", "Q3-2025", "Share of Total"],
            ["Cloud Platform Revenue", "$730.0M", "60.8%"],
            ["AI Infrastructure Revenue", "$330.0M", "27.5%"],
            ["Professional Services Revenue", "$140.0M", "11.7%"],
            ["Total Segment Revenue", "$1,200.0M", "100.0%"],
        ],
        "mda": [
            "Why Operating Margin Dropped in Q3-2025: Consolidated operating margin contracted from 19.0% in Q3-2024 (and 20.0% in Q2-2025) to 14.5% in Q3-2025 due to three primary drivers: (1) accelerated depreciation on newly energized GPU clusters and short-term third-party cloud capacity leases raised Cost of Revenue to $396.0M, pulling gross margin down to 67.0% as new clusters averaged only 61% utilization during initial ramp; (2) Research & Development expense rose 25.7% YoY to $264.0M following the hiring of 180 senior AI systems and kernel engineers; and (3) General & Administrative expense rose to $104.0M due to $18.0M in one-time European data-residency compliance, audit, and legal restructuring costs.",
            "Segment Performance: AI Infrastructure grew rapidly to $330.0M (+37.5% YoY vs $240.0M in Q3-2024), now representing 27.5% of total revenue. Cloud Platform delivered $730.0M (+17.7% YoY), while Professional Services remained flat at $140.0M.",
            "Cash Flow & Balance Sheet: Free cash flow moderated to $118.0M because capital expenditures surged to $248.0M for high-density liquid-cooled data center buildouts. Management retired $5.0M of debt during the quarter while maintaining $2,540.0M in cash and equivalents."
        ],
        "risk_factors": [
            "GPU Utilization & Depreciation Risk: If enterprise AI Infrastructure workload onboarding trails management's forecast of 78% utilization in Q4-2025, fixed cluster depreciation could prolong gross and operating margin pressure.",
            "Third-Party Capacity Lease Exposure: Short-term multi-cloud capacity leases executed to satisfy peak inference demand carry lower unit margins than owned data centers and remain a drag until owned halls reach full capacity.",
            "European Sovereign Cloud & Regulatory Risk: Compliance obligations under EU data-residency frameworks required $18.0M in one-time Q3-2025 G&A costs and may elevate ongoing regional operating expenses.",
            "Elevated Capital Intensity: Sustaining high CapEx ($248.0M in Q3-2025) reduces near-term free cash flow conversion and raises execution risk if demand growth moderates."
        ],
        "guidance": [
            "Q4-2025 Outlook: Management expects Q4-2025 total revenue between $1,260M and $1,290M, representing continued acceleration in AI Infrastructure bookings.",
            "Margin Recovery Path: Operating margin is projected to rebound to 16.0%–17.0% in Q4-2025 as new GPU cluster utilization improves from 61% to 78%, higher-cost third-party capacity leases roll off, and the $18.0M one-time European compliance expense does not recur.",
            "Capital Discipline: Management anticipates quarterly CapEx moderating modestly in the first half of fiscal 2026 as major liquid-cooled data center expansions complete."
        ],
    },
    {
        "filename": "VertexMotors_Q3_2025_Earnings.pdf",
        "company": "Vertex Motors Corp.",
        "ticker": "VTXM",
        "quarter": "Q3-2025",
        "period_end": "September 30, 2025",
        "headline": "Vertex Motors Reports Q3-2025 Revenue of $4.40B; Operating Loss of ($185.0M) / (4.2%) Margin",
        "subtitle": "Illustrative Quarterly Earnings Release (Modeled on SEC 10-Q / 8-K Exhibit Format)",
        "executive_summary": [
            "Vertex Motors Corp. (NYSE: VTXM) posted Q3-2025 total revenue of $4.40B ($4,400.0M), reflecting steady Hybrid & ICE vehicle shipments alongside growing Energy & Services subscriptions.",
            "Despite positive gross profit of $528.0M (12.0% gross margin), heavy next-generation EV platform R&D and battery plant retooling pushed operating income to an operating loss of ($185.0M), representing a (4.2%) operating margin.",
            "Net loss totaled ($220.0M), or (5.0%) net margin and ($0.48) diluted EPS. Free cash flow was ($310.0M) after $490.0M of factory CapEx. Liquidity remained solid with $3,850.0M in cash and equivalents and $2,940.0M in total debt."
        ],
        "income_table": [
            ["Metric", "Q3-2025", "Unit Note"],
            ["Total Revenue", "$4.40B", "USD Billions"],
            ["Cost of Revenue", "$3,872.0M", "USD Millions"],
            ["Gross Profit", "$528.0M", "USD Millions"],
            ["Gross Margin", "12.0%", "Percent"],
            ["Research & Development", "$410.0M", "USD Millions"],
            ["Sales & Marketing", "$198.0M", "USD Millions"],
            ["General & Administrative", "$105.0M", "USD Millions"],
            ["Operating Income", "($185.0M)", "USD Millions (Loss)"],
            ["Operating Margin", "(4.2%)", "Percent (Loss)"],
            ["Net Income", "($220.0M)", "USD Millions (Loss)"],
            ["Net Margin", "(5.0%)", "Percent (Loss)"],
            ["Diluted EPS", "($0.48)", "USD / Share (Loss)"],
            ["Free Cash Flow", "($310.0M)", "USD Millions (Outflow)"],
            ["Capital Expenditures", "$490.0M", "USD Millions"],
            ["Cash & Equivalents", "$3,850.0M", "USD Millions"],
            ["Total Debt", "$2,940.0M", "USD Millions"],
        ],
        "segment_table": [
            ["Segment", "Q3-2025", "Share of Total"],
            ["EV Division Revenue", "$1,850.0M", "42.0%"],
            ["Hybrid & ICE Revenue", "$2,120.0M", "48.2%"],
            ["Energy & Services Revenue", "$430.0M", "9.8%"],
            ["Total Segment Revenue", "$4,400.0M", "100.0%"],
        ],
        "mda": [
            "Profitability & Loss Drivers: Vertex Motors recorded an operating loss of ($185.0M) and operating margin of (4.2%) in Q3-2025 primarily because R&D expense climbed to $410.0M for autonomous driver-assistance software and next-generation solid-state battery architecture, while EV pricing competition compressed gross margin to 12.0%.",
            "Segment Mix: Hybrid & ICE contributed $2,120.0M and remained cash-generative, helping partially offset EV Division startup losses on $1,850.0M of revenue. Energy & Services expanded to $430.0M on commercial fleet charging contracts.",
            "Liquidity & Capital Allocation: Capital expenditures of $490.0M for Michigan battery assembly retooling drove negative free cash flow of ($310.0M). Management emphasized that $3,850.0M in cash reserves comfortably funds the ongoing transition roadmap."
        ],
        "risk_factors": [
            "Battery Raw Material & Tariff Volatility: Fluctuations in lithium, nickel, and imported cathode tariffs could further pressure EV Division gross margins and delay breakeven timing.",
            "EV Pricing Competition & Incentive Risk: Sustained discounting by competing automakers and potential changes in federal EV tax credits could reduce average selling prices.",
            "High Fixed Cost Absorption: Lower-than-expected EV factory utilization increases per-unit depreciation and could widen operating losses beyond (4.2%)."
        ],
        "guidance": [
            "For Q4-2025, Vertex Motors expects battery pack cost reductions of approximately 8% per kWh as domestic cell assembly ramps toward initial run-rate volume.",
            "Management reaffirmed its strategic objective to return consolidated operating margin toward breakeven by late fiscal 2026 through disciplined EV platform standardization and higher-margin Energy & Services growth."
        ],
    },
]


def _build_styles():
    styles = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#1E40AF"),
            fontName="Helvetica-Bold",
            spaceAfter=4,
        ),
        "title": ParagraphStyle(
            "Title",
            parent=styles["Heading1"],
            fontSize=17,
            leading=21,
            textColor=colors.HexColor("#0F172A"),
            fontName="Helvetica-Bold",
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=styles["Normal"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#64748B"),
            fontName="Helvetica-Oblique",
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "Section",
            parent=styles["Heading2"],
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#0F172A"),
            fontName="Helvetica-Bold",
            spaceBefore=12,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontSize=9.8,
            leading=14.2,
            textColor=colors.HexColor("#1E293B"),
            fontName="Helvetica",
            spaceAfter=7,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=styles["Normal"],
            fontSize=8.2,
            leading=11,
            textColor=colors.HexColor("#475569"),
            fontName="Helvetica",
        ),
    }


def _make_table(rows: List[List[str]], col_widths: List[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.2),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9.0),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("ALIGN", (2, 0), (2, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    return tbl


def _header_footer(filing: Dict[str, Any]):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 7.8)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(
            0.65 * inch,
            LETTER[1] - 0.42 * inch,
            f"{filing['company']} ({filing['ticker']})  |  {filing['quarter']} Earnings Release",
        )
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawRightString(
            LETTER[0] - 0.65 * inch,
            LETTER[1] - 0.42 * inch,
            f"Period Ended {filing['period_end']}",
        )
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, LETTER[1] - 0.48 * inch, LETTER[0] - 0.65 * inch, LETTER[1] - 0.48 * inch)
        canvas.line(0.65 * inch, 0.55 * inch, LETTER[0] - 0.65 * inch, 0.55 * inch)
        canvas.drawString(
            0.65 * inch,
            0.38 * inch,
            "Illustrative filing for Earnings & PDF Hybrid RAG Analyst demo. Not audited financial advice.",
        )
        canvas.drawRightString(
            LETTER[0] - 0.65 * inch,
            0.38 * inch,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    return draw


def generate_filing_pdf(filing: Dict[str, Any], out_dir: Path = RAW_PDF_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filing["filename"]
    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title=f"{filing['company']} {filing['quarter']} Earnings Release",
        author=filing["company"],
    )

    story = []

    # Page 1: Executive Summary & Financial Highlights
    story.append(
        Paragraph(
            f"EARNINGS RELEASE  •  TICKER: {filing['ticker']}  •  FISCAL PERIOD: {filing['quarter']}",
            styles["kicker"],
        )
    )
    story.append(Paragraph(filing["headline"], styles["title"]))
    story.append(Paragraph(filing["subtitle"], styles["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1E40AF"), spaceAfter=10))

    story.append(Paragraph("Executive Summary", styles["section"]))
    for para in filing["executive_summary"]:
        story.append(Paragraph(para, styles["body"]))

    story.append(Spacer(1, 8))
    story.append(Paragraph("Key Quarterly Snapshot", styles["meta"]))
    story.append(Spacer(1, 4))
    snapshot_rows = [
        ["Metric", "Reported Value", "Period"],
        [filing["income_table"][1][0], filing["income_table"][1][1], filing["quarter"]],
        [filing["income_table"][4][0], filing["income_table"][4][1], filing["quarter"]],
        [filing["income_table"][8][0], filing["income_table"][8][1], filing["quarter"]],
        [filing["income_table"][9][0], filing["income_table"][9][1], filing["quarter"]],
        [filing["income_table"][10][0], filing["income_table"][10][1], filing["quarter"]],
        [filing["income_table"][12][0], filing["income_table"][12][1], filing["quarter"]],
        [filing["income_table"][13][0], filing["income_table"][13][1], filing["quarter"]],
    ]
    story.append(_make_table(snapshot_rows, [2.9 * inch, 2.0 * inch, 2.1 * inch]))
    story.append(PageBreak())

    # Page 2: Income Statement & Segment Results (Digital Financial Tables)
    story.append(Paragraph(f"Condensed Consolidated Financial Summary — {filing['quarter']}", styles["section"]))
    story.append(
        Paragraph(
            f"Table 1 presents reported financial metrics for {filing['company']} ({filing['ticker']}) "
            f"for the fiscal period ended {filing['period_end']}. Parentheses denote negative values or losses.",
            styles["body"],
        )
    )
    story.append(_make_table(filing["income_table"], [3.1 * inch, 1.9 * inch, 2.0 * inch]))

    story.append(Spacer(1, 14))
    story.append(Paragraph(f"Segment Revenue Breakdown — {filing['quarter']}", styles["section"]))
    story.append(
        Paragraph(
            f"Table 2 disaggregates {filing['quarter']} total revenue by operating segment (USD Millions).",
            styles["body"],
        )
    )
    story.append(_make_table(filing["segment_table"], [3.1 * inch, 1.9 * inch, 2.0 * inch]))
    story.append(PageBreak())

    # Page 3: MD&A (Management's Discussion & Analysis)
    story.append(Paragraph("Management's Discussion and Analysis (MD&A)", styles["section"]))
    story.append(
        Paragraph(
            f"Operational Commentary for {filing['company']} ({filing['ticker']}) — {filing['quarter']}",
            styles["subtitle"],
        )
    )
    for para in filing["mda"]:
        story.append(Paragraph(para, styles["body"]))
    story.append(PageBreak())

    # Page 4: Risk Factors & Guidance / Outlook
    story.append(Paragraph("Risk Factors", styles["section"]))
    for idx, rf in enumerate(filing["risk_factors"], start=1):
        story.append(Paragraph(f"<b>{idx}.</b> {rf}", styles["body"]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("Guidance & Outlook", styles["section"]))
    for para in filing["guidance"]:
        story.append(Paragraph(para, styles["body"]))

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
    story.append(
        Paragraph(
            "Forward-Looking Statements: This illustrative document includes forward-looking commentary "
            "intended solely to demonstrate section-aware retrieval, citation verification, and abstention "
            "handling in the Earnings & PDF Hybrid RAG Analyst system.",
            styles["meta"],
        )
    )

    cb = _header_footer(filing)
    doc.build(story, onFirstPage=cb, onLaterPages=cb)
    return out_path


def generate_all() -> List[Path]:
    paths = [generate_filing_pdf(f) for f in FILINGS]
    for p in paths:
        print(f"Generated: {p}")
    return paths


if __name__ == "__main__":
    generate_all()
