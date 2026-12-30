"""Tests for the Vercel serverless FastAPI entrypoint, snapshot, reports, and assistant."""

from __future__ import annotations

from api.index import (
    AssistantRequest,
    ChurnRequest,
    api_health,
    ask_assistant_serverless,
    export_analytics_summary,
    export_sales_report_csv,
    get_categories,
    get_customer_analytics,
    get_daily_trend,
    get_forecast,
    get_forecast_backtest,
    get_full_snapshot,
    get_inventory_analytics,
    get_kpis,
    get_ml_metrics,
    get_segments,
    get_top_products,
    get_weekly_trend,
    predict_churn_serverless,
)


def test_vercel_api_endpoints_and_snapshot() -> None:
    """Vercel FastAPI handlers should serve real KPIs, inventory, CLV, ML, reports, and Q&A."""
    assert api_health()["status"] == "ok"
    snap = get_full_snapshot()
    for required_key in (
        "kpis",
        "daily_trend",
        "weekly_trend",
        "monthly_trend",
        "category_performance",
        "inventory_analytics",
        "customer_analytics",
        "ml_metrics",
        "forecast_30d",
        "forecast_backtest",
    ):
        assert required_key in snap

    kpis = get_kpis()["kpis"]
    assert kpis["total_realized_revenue"] > 0
    assert kpis["total_customers"] >= kpis["active_customers"] > 0
    assert kpis["total_products"] > 0

    assert len(get_daily_trend()) > 0
    assert len(get_weekly_trend()) > 0
    assert len(get_categories()) == 6
    assert len(get_top_products(category="Electronics", limit=10)) == 10

    cust = get_customer_analytics()
    assert cust["clv_summary"]["avg_clv"] > 0
    assert len(cust["new_vs_returning_monthly"]) > 0
    assert len(cust["retention_cohorts"]) > 0

    inv = get_inventory_analytics(status="All", velocity="All", category="All")
    assert inv["summary"]["total_skus"] > 0
    assert len(inv["products"]) == inv["summary"]["total_skus"]

    fc = get_forecast()
    assert len(fc) == 30
    assert {"lower_95", "upper_95", "predicted_revenue"}.issubset(fc[0].keys())
    assert len(get_forecast_backtest()) > 0
    assert len(get_segments()) >= 3
    assert "churn" in get_ml_metrics()

    churn_out = predict_churn_serverless(
        ChurnRequest(recency_days=120, frequency=2, monetary=100.0, loyalty_tier="Bronze")
    )
    assert 0.0 <= churn_out["churn_probability"] <= 1.0
    assert 0.0 <= churn_out["prediction_confidence"] <= 1.0
    assert churn_out["churn_risk_tier"] in {"Low", "Medium", "High"}

    csv_resp = export_sales_report_csv(category="Electronics")
    assert csv_resp.status_code == 200
    assert "year_month,category,order_count" in csv_resp.body.decode("utf-8")

    summary_out = export_analytics_summary(category="Electronics")
    assert summary_out["filtered_totals"]["revenue"] > 0

    ans_fc = ask_assistant_serverless(AssistantRequest(question="What is the 30 day sales forecast?"))
    assert ans_fc["intent"] == "sales_forecast"
    assert len(ans_fc["data"]) == 30

    ans_inv = ask_assistant_serverless(AssistantRequest(question="Show low stock inventory alerts"))
    assert ans_inv["intent"] == "inventory_health"
    assert len(ans_inv["data"]) > 0

    ans_clv = ask_assistant_serverless(AssistantRequest(question="What is average CLV and retention?"))
    assert ans_clv["intent"] == "customer_lifetime_retention"
    assert len(ans_clv["data"]) > 0
