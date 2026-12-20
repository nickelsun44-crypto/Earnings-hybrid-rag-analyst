"""End-to-end automated tests for Earnings & PDF Hybrid RAG Analyst."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import ABSTENTION_MESSAGE, DUCKDB_PATH
from app.router import route_query
from app.sql_engine import ReadOnlySQLEngine
from app.synthesizer import EarningsAnalyst
from pipelines.normalize_metrics import parse_financial_value


def test_unit_and_sign_normalization():
    assert parse_financial_value("$1.20B")["value"] == 1200.0
    assert parse_financial_value("$1.20B")["unit"] == "USD_M"
    assert parse_financial_value("$1,200.0M")["value"] == 1200.0
    assert parse_financial_value("($185.0M)")["value"] == -185.0
    assert parse_financial_value("($185.0M)")["is_negative"] is True
    assert parse_financial_value("(4.2%)", metric_kind="pct")["value"] == -4.2
    assert parse_financial_value("(4.2%)", metric_kind="pct")["unit"] == "pct"
    assert parse_financial_value("($0.48)", metric_kind="per_share")["value"] == -0.48


def test_router_intents():
    assert route_query("What was NovaCloud revenue in Q3-2025?").intent == "SQL"
    assert route_query("What key risk factors did NovaCloud disclose?").intent == "RAG"
    assert route_query("Why did NovaCloud's operating margin drop in Q3-2025?").intent == "HYBRID"


def test_read_only_sql_guard():
    assert DUCKDB_PATH.exists(), "Run ingestion pipeline before tests."
    engine = ReadOnlySQLEngine()
    with pytest.raises(PermissionError):
        engine.execute_safe_sql("DROP TABLE financial_metrics")
    with pytest.raises(PermissionError):
        engine.execute_safe_sql("DELETE FROM financial_metrics")


def test_margin_ratio_consistency():
    engine = ReadOnlySQLEngine()
    checks = engine.run_ratio_checks()
    assert len(checks) >= 9
    assert all(c["status"] == "PASS" for c in checks), f"Ratio mismatch: {checks}"


def test_hybrid_analyst_end_to_end():
    analyst = EarningsAnalyst()

    # 1. Unit normalization ($1.20B -> $1,200.0M)
    r_num = analyst.answer("What was NovaCloud's total revenue in Q3-2025 in millions?", mode="hybrid")
    assert "1,200.0M" in r_num["answer"]
    assert r_num["verification"]["status"] == "VERIFIED"

    # 2. Hybrid why-margin-dropped query
    r_hyb = analyst.answer("Why did NovaCloud's operating margin drop in Q3-2025?", mode="hybrid")
    assert r_hyb["plan"]["intent"] == "HYBRID"
    assert "14.5%" in r_hyb["answer"]
    assert "depreciation" in r_hyb["answer"].lower()
    assert r_hyb["verification"]["citation_accuracy"] == 1.0

    # 3. Sign normalization for negative operating margin (4.2%)
    r_loss = analyst.answer("What was Vertex Motors' operating income and operating margin in Q3-2025?", mode="hybrid")
    assert "-$185.0M" in r_loss["answer"]
    assert "-4.2%" in r_loss["answer"]

    # 4. Abstention on unanswerable question
    r_abs = analyst.answer("What was NovaCloud's customer churn rate in Q3-2025?", mode="hybrid")
    assert r_abs["abstained"] is True
    assert ABSTENTION_MESSAGE in r_abs["answer"]
