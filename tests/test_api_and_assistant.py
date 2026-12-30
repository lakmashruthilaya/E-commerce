"""Integration tests for the AI Business Assistant and FastAPI route handlers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ai_assistant.assistant import BusinessAssistant
from src.api.main import (
    app,
    ask_assistant,
    get_category_performance,
    get_customer_segments,
    get_executive_kpis,
    get_forecast_backtest,
    get_high_risk_customers,
    get_inventory_health,
    get_ml_metrics,
    get_monthly_trend,
    get_new_vs_returning,
    get_payment_methods,
    get_regional_performance,
    get_sales_forecast,
    get_top_products,
    get_weekly_trend,
    health_check,
    predict_churn,
)
from src.api.schemas import AssistantQueryRequest, ChurnPredictionRequest
from src.data_generation.generator import GeneratorConfig, generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.ml.evaluate import run_all_ml_pipelines
from src.utils.exceptions import AssistantQueryError
from src.warehouse.local_sql_runner import LocalWarehouseRunner


def test_assistant_and_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Assistant and FastAPI endpoints should serve real warehouse and ML outputs."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    rpt_dir = tmp_path / "reports"
    db_path = tmp_path / "api_test.duckdb"

    cfg = GeneratorConfig(num_customers=220, num_products=30, num_orders=1400, random_seed=33)
    generate_all_datasets(config=cfg, output_dir=raw_dir)
    run_cleaning_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, report_path=rpt_dir / "clean.json")
    runner = LocalWarehouseRunner(db_path=db_path)
    runner.build_star_schema(processed_dir=proc_dir)
    run_all_ml_pipelines(processed_dir=proc_dir, artifacts_dir=art_dir, reports_dir=rpt_dir)

    assistant = BusinessAssistant(db_path=db_path, processed_dir=proc_dir, reports_dir=rpt_dir)
    for question, expected_intent in [
        ("What is our total revenue and gross margin?", "executive_kpis"),
        ("Which top products generate the most revenue?", "top_products"),
        ("What is the 30 day sales forecast?", "sales_forecast"),
        ("How many customers are at high churn risk?", "churn_risk"),
        ("Show customer segments breakdown", "customer_segments"),
        ("SQL: SELECT COUNT(*) AS total_orders FROM FACT_ORDERS", "custom_sql"),
    ]:
        resp = assistant.ask(question)
        assert resp.intent == expected_intent
        assert len(resp.data) > 0
        assert len(resp.answer) > 10

    with pytest.raises(AssistantQueryError):
        assistant.ask("SQL: DROP TABLE FACT_ORDERS")

    # Point FastAPI settings paths to isolated tmp_path artifacts
    from config.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings.paths, "duckdb_path", db_path)
    monkeypatch.setattr(settings.paths, "data_processed_dir", proc_dir)
    monkeypatch.setattr(settings.paths, "models_artifacts_dir", art_dir)
    monkeypatch.setattr(settings.paths, "models_reports_dir", rpt_dir)

    registered_paths = {route.path for route in app.routes}
    assert {
        "/health",
        "/analytics/kpis",
        "/analytics/monthly-trend",
        "/analytics/top-products",
        "/analytics/regions",
        "/analytics/payment-methods",
        "/ml/metrics",
        "/ml/forecast",
        "/ml/segments",
        "/ml/churn/high-risk",
        "/ml/predict-churn",
        "/assistant/ask",
    }.issubset(registered_paths)

    assert health_check()["status"] == "ok"
    assert get_executive_kpis()["kpis"]["total_realized_revenue"] > 0
    assert len(get_monthly_trend()) > 0
    assert len(get_top_products()) > 0
    assert len(get_regional_performance()) > 0
    assert len(get_payment_methods()) > 0
    assert len(get_weekly_trend()) > 0
    assert len(get_category_performance()) > 0
    assert len(get_inventory_health()) > 0
    assert len(get_new_vs_returning()) > 0
    assert len(get_forecast_backtest()) > 0
    assert "forecasting" in get_ml_metrics()
    assert len(get_sales_forecast()) == settings.ml.forecast_horizon_days
    assert len(get_customer_segments()) >= 3
    assert len(get_high_risk_customers(limit=5)) == 5

    churn_req = ChurnPredictionRequest(
        age=41,
        region="Europe",
        acquisition_channel="Paid Social",
        loyalty_tier="Bronze",
        tenure_days=320,
        recency_days=100,
        frequency=2,
        monetary=90.0,
        avg_order_value=45.0,
        avg_discount_pct=0.05,
        avg_delivery_days=8.0,
        return_cancel_rate=0.2,
        category_diversity=1,
        total_items=2,
        order_rate_per_month=0.18,
    )
    churn_resp = predict_churn(churn_req)
    assert churn_resp.churn_risk_tier in {"Low", "Medium", "High"}
    assert 0.0 <= churn_resp.churn_probability <= 1.0

    ask_resp = ask_assistant(AssistantQueryRequest(question="Show regional performance"))
    assert ask_resp.intent == "regional_performance"
    assert len(ask_resp.data) > 0
