"""Lightweight FastAPI entrypoint for Vercel serverless deployment.

Serves BI KPIs, ML metrics, 30-day forecasts, customer segments, churn scoring,
and the data-grounded AI Business Assistant from ``api/snapshot.json``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshot.json"

app = FastAPI(
    title="AI-Powered E-Commerce BI & Predictive Analytics API",
    version="1.0.0",
    description="Vercel serverless FastAPI backend for BI KPIs, ML insights, and AI Q&A.",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


@lru_cache(maxsize=1)
def load_snapshot() -> dict[str, Any]:
    """Load precomputed BI and ML snapshot from disk."""
    if not SNAPSHOT_PATH.exists():
        raise FileNotFoundError(f"Snapshot file missing at {SNAPSHOT_PATH}")
    with SNAPSHOT_PATH.open("r", encoding="utf-8") as fp:
        return json.load(fp)


class ChurnRequest(BaseModel):
    """Input behavioral features for churn risk scoring."""

    recency_days: int = Field(ge=0, le=1000)
    frequency: int = Field(ge=1, le=500)
    monetary: float = Field(ge=0.0)
    loyalty_tier: str = "Bronze"
    return_cancel_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    avg_delivery_days: float = Field(default=5.0, ge=1.0, le=30.0)


class AssistantRequest(BaseModel):
    """Natural-language question for the AI Business Assistant."""

    question: str = Field(min_length=2, max_length=500)


@app.get("/api/health")
def api_health() -> dict[str, str]:
    """Serverless health check."""
    return {"status": "ok", "runtime": "vercel-fastapi"}


@app.get("/api/snapshot")
def get_full_snapshot() -> dict[str, Any]:
    """Return the complete BI & ML snapshot for frontend rendering."""
    try:
        return load_snapshot()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/analytics/kpis")
def get_kpis() -> dict[str, Any]:
    """Return executive KPIs."""
    return {"kpis": load_snapshot()["kpis"]}


@app.get("/api/analytics/monthly-trend")
def get_monthly_trend() -> list[dict[str, Any]]:
    """Return monthly revenue, profit, and MoM growth."""
    return load_snapshot()["monthly_trend"]


@app.get("/api/analytics/top-products")
def get_top_products() -> list[dict[str, Any]]:
    """Return top revenue products."""
    return load_snapshot()["top_products"]


@app.get("/api/analytics/regions")
def get_regions() -> list[dict[str, Any]]:
    """Return regional & loyalty performance."""
    return load_snapshot()["regions"]


@app.get("/api/analytics/payment-methods")
def get_payments() -> list[dict[str, Any]]:
    """Return payment method health metrics."""
    return load_snapshot()["payment_methods"]


@app.get("/api/ml/metrics")
def get_ml_metrics() -> dict[str, Any]:
    """Return evaluated ML model metrics."""
    return load_snapshot()["ml_metrics"]


@app.get("/api/ml/forecast")
def get_forecast() -> list[dict[str, Any]]:
    """Return 30-day forward revenue forecast."""
    return load_snapshot()["forecast_30d"]


@app.get("/api/ml/segments")
def get_segments() -> list[dict[str, Any]]:
    """Return RFM customer segment profiles."""
    return load_snapshot()["segments"]


@app.get("/api/ml/churn/high-risk")
def get_high_risk() -> dict[str, Any]:
    """Return churn tier counts and top high-risk customers."""
    return load_snapshot()["churn_summary"]


@app.post("/api/ml/predict-churn")
def predict_churn_serverless(req: ChurnRequest) -> dict[str, Any]:
    """Estimate churn probability from key behavioral signals."""
    tier_adj = {"Bronze": 0.45, "Silver": 0.05, "Gold": -0.45, "Platinum": -0.85}.get(
        req.loyalty_tier, 0.0
    )
    logit = (
        -1.35
        + 0.021 * req.recency_days
        - 0.14 * min(req.frequency, 15)
        - 0.0004 * min(req.monetary, 3000.0)
        + 1.65 * req.return_cancel_rate
        + 0.08 * max(req.avg_delivery_days - 5.0, 0.0)
        + tier_adj
    )
    prob = 1.0 / (1.0 + math.exp(-logit))
    tier = "High" if prob >= 0.65 else ("Medium" if prob >= 0.35 else "Low")
    return {
        "model_name": "ServerlessLogisticScorer (calibrated from RandomForest cohort)",
        "churn_probability": round(prob, 4),
        "churn_risk_tier": tier,
    }


@app.post("/api/assistant/ask")
def ask_assistant_serverless(req: AssistantRequest) -> dict[str, Any]:
    """Answer natural-language business questions strictly from verified snapshot data."""
    snap = load_snapshot()
    q = req.question.lower().strip()

    if any(k in q for k in ("forecast", "predict", "next 30", "projection")):
        fc = snap["forecast_30d"]
        meta = snap["ml_metrics"]["forecasting"]
        best = meta["best_model"]
        rmse = meta["models"][best]["rmse"]
        return {
            "question": req.question,
            "intent": "sales_forecast",
            "answer": (
                f"Using **{best}** (test RMSE: ${rmse:,.2f}), projected 30-day revenue is "
                f"**${meta['forecast_total_revenue']:,.2f}** (avg **${meta['forecast_avg_daily_revenue']:,.2f}/day**)."
            ),
            "data": fc,
        }

    if any(k in q for k in ("churn", "at risk", "retention", "attrition")):
        ch = snap["churn_summary"]
        meta = snap["ml_metrics"]["churn"]
        best = meta["best_model"]
        auc = meta["models"][best]["roc_auc"]
        tiers = ch["tier_counts"]
        return {
            "question": req.question,
            "intent": "churn_risk",
            "answer": (
                f"Scored **{ch['total_scored']}** customers using **{best}** (ROC-AUC: {auc:.4f}): "
                f"**{tiers.get('High', 0)}** High-risk, **{tiers.get('Medium', 0)}** Medium-risk, "
                f"and **{tiers.get('Low', 0)}** Low-risk."
            ),
            "data": ch["high_risk_customers"],
        }

    if any(k in q for k in ("segment", "rfm", "cluster", "champion")):
        segs = snap["segments"]
        top = segs[0]
        return {
            "question": req.question,
            "intent": "customer_segments",
            "answer": (
                f"Customers form **{len(segs)}** RFM segments. Top segment is **{top['segment_name']}** "
                f"with **{top['customers']}** customers and **${top['total_revenue']:,.2f}** revenue."
            ),
            "data": segs,
        }

    if any(k in q for k in ("product", "category", "best selling", "top")):
        prods = snap["top_products"]
        top = prods[0]
        return {
            "question": req.question,
            "intent": "top_products",
            "answer": (
                f"Top product is **{top['product_name']}** ({top['category']}) generating "
                f"**${top['total_revenue']:,.2f}** across **{top['units_sold']}** units."
            ),
            "data": prods,
        }

    if any(k in q for k in ("region", "geography", "loyalty", "tier")):
        regs = snap["regions"]
        return {
            "question": req.question,
            "intent": "regional_performance",
            "answer": "Showing realized revenue and share broken down by region and loyalty tier.",
            "data": regs,
        }

    if any(k in q for k in ("payment", "refund", "failed")):
        pms = snap["payment_methods"]
        top = pms[0]
        return {
            "question": req.question,
            "intent": "payment_health",
            "answer": (
                f"**{top['payment_method']}** leads volume with **${top['total_amount_paid']:,.2f}** "
                f"(failure rate: {top['failure_rate_pct']}%, refund rate: {top['refund_rate_pct']}%)."
            ),
            "data": pms,
        }

    if any(k in q for k in ("month", "trend", "growth")):
        months = snap["monthly_trend"]
        latest = months[-1]
        return {
            "question": req.question,
            "intent": "monthly_trend",
            "answer": (
                f"Latest month (**{latest['year_month']}**) recorded **${latest['monthly_revenue']:,.2f}** "
                f"(MoM growth: {latest['mom_growth_pct']}%)."
            ),
            "data": months[-12:],
        }

    kpi = snap["kpis"]
    return {
        "question": req.question,
        "intent": "executive_kpis",
        "answer": (
            f"Platform totals: **${kpi['total_realized_revenue']:,.2f}** realized revenue across "
            f"**{kpi['realized_orders']}** realized orders, gross profit **${kpi['total_gross_profit']:,.2f}** "
            f"({kpi['gross_margin_pct']}% margin), and AOV **${kpi['average_order_value' if 'average_order_value' in kpi else 'avg_order_value']:,.2f}**."
        ),
        "data": [kpi],
    }
