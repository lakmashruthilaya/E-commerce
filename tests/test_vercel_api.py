"""Tests for the Vercel serverless FastAPI entrypoint and snapshot."""

from __future__ import annotations

from api.index import (
    AssistantRequest,
    ChurnRequest,
    api_health,
    ask_assistant_serverless,
    get_forecast,
    get_full_snapshot,
    get_kpis,
    get_ml_metrics,
    get_segments,
    predict_churn_serverless,
)


def test_vercel_api_endpoints_and_snapshot() -> None:
    """Vercel FastAPI handlers should serve real snapshot KPIs, ML metrics, and assistant Q&A."""
    assert api_health()["status"] == "ok"
    snap = get_full_snapshot()
    assert "kpis" in snap and "ml_metrics" in snap
    assert get_kpis()["kpis"]["total_realized_revenue"] > 0
    assert len(get_forecast()) == 30
    assert len(get_segments()) >= 3
    assert "churn" in get_ml_metrics()

    churn_out = predict_churn_serverless(
        ChurnRequest(recency_days=120, frequency=2, monetary=100.0, loyalty_tier="Bronze")
    )
    assert 0.0 <= churn_out["churn_probability"] <= 1.0
    assert churn_out["churn_risk_tier"] in {"Low", "Medium", "High"}

    ans = ask_assistant_serverless(AssistantRequest(question="What is the 30 day sales forecast?"))
    assert ans["intent"] == "sales_forecast"
    assert len(ans["data"]) == 30
