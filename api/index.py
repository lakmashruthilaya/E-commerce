"""Lightweight FastAPI entrypoint for Vercel serverless deployment.

Serves BI KPIs, sales/customer/inventory analytics, ML metrics, 30-day forecasts,
CSV/JSON report exports, and the data-grounded AI Business Assistant from ``api/snapshot.json``.
"""

from __future__ import annotations

import csv
import io
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshot.json"

app = FastAPI(
    title="AI-Powered E-Commerce BI & Predictive Analytics API",
    version="2.0.0",
    description="Vercel serverless FastAPI backend for BI KPIs, Inventory, Customer CLV, ML & AI Q&A.",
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
    return {"status": "ok", "runtime": "vercel-fastapi", "version": "2.0.0"}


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


@app.get("/api/analytics/daily-trend")
def get_daily_trend(
    start_date: Annotated[str | None, Query()] = None,
    end_date: Annotated[str | None, Query()] = None,
) -> list[dict[str, Any]]:
    """Return daily revenue and rolling 7-day average, optionally date-filtered."""
    rows = load_snapshot().get("daily_trend", [])
    if start_date:
        rows = [r for r in rows if r["order_date"] >= start_date]
    if end_date:
        rows = [r for r in rows if r["order_date"] <= end_date]
    return rows


@app.get("/api/analytics/weekly-trend")
def get_weekly_trend() -> list[dict[str, Any]]:
    """Return weekly revenue and rolling 4-week average."""
    return load_snapshot().get("weekly_trend", [])


@app.get("/api/analytics/monthly-trend")
def get_monthly_trend() -> list[dict[str, Any]]:
    """Return monthly revenue, profit, and MoM growth."""
    return load_snapshot()["monthly_trend"]


@app.get("/api/analytics/categories")
def get_categories() -> list[dict[str, Any]]:
    """Return category-level revenue, profit, margin, and share."""
    return load_snapshot().get("category_performance", [])


@app.get("/api/analytics/top-products")
def get_top_products(
    category: Annotated[str | None, Query()] = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return top revenue products, optionally filtered by category."""
    rows = load_snapshot()["top_products"]
    if category and category != "All":
        rows = [r for r in rows if r["category"] == category]
    return rows[: max(1, min(limit, 250))]


@app.get("/api/analytics/regions")
def get_regions() -> list[dict[str, Any]]:
    """Return regional & loyalty performance."""
    return load_snapshot()["regions"]


@app.get("/api/analytics/payment-methods")
def get_payments() -> list[dict[str, Any]]:
    """Return payment method health metrics."""
    return load_snapshot()["payment_methods"]


@app.get("/api/analytics/customers")
def get_customer_analytics() -> dict[str, Any]:
    """Return new vs returning trends, CLV summary, tier CLV, and cohort retention."""
    return load_snapshot().get("customer_analytics", {})


@app.get("/api/analytics/inventory")
def get_inventory_analytics(
    status: Annotated[str | None, Query()] = None,
    velocity: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Return inventory stock overview and filtered SKU rows."""
    inv = load_snapshot().get("inventory_analytics", {"summary": {}, "products": []})
    rows = inv.get("products", [])
    if status and status != "All":
        rows = [r for r in rows if r["stock_status"] == status]
    if velocity and velocity != "All":
        rows = [r for r in rows if r["velocity_tier"] == velocity]
    if category and category != "All":
        rows = [r for r in rows if r["category"] == category]
    return {"summary": inv.get("summary", {}), "products": rows}


@app.get("/api/ml/metrics")
def get_ml_metrics() -> dict[str, Any]:
    """Return evaluated ML model metrics."""
    return load_snapshot()["ml_metrics"]


@app.get("/api/ml/forecast")
def get_forecast() -> list[dict[str, Any]]:
    """Return 30-day forward revenue forecast with 95% confidence bounds."""
    return load_snapshot()["forecast_30d"]


@app.get("/api/ml/forecast/backtest")
def get_forecast_backtest() -> list[dict[str, Any]]:
    """Return chronological test-set Actual vs Predicted daily revenue comparison."""
    return load_snapshot().get("forecast_backtest", [])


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
    """Estimate churn probability and prediction confidence from behavioral signals."""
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
    confidence = min(0.99, round(abs(prob - 0.5) * 2.0, 4))
    return {
        "model_name": "ServerlessLogisticScorer (calibrated from RandomForest cohort)",
        "churn_probability": round(prob, 4),
        "churn_risk_tier": tier,
        "prediction_confidence": confidence,
    }


def _filter_monthly_category_rows(
    start_month: str | None,
    end_month: str | None,
    category: str | None,
) -> list[dict[str, Any]]:
    rows = load_snapshot().get("monthly_category_sales", [])
    if start_month:
        rows = [r for r in rows if r["year_month"] >= start_month]
    if end_month:
        rows = [r for r in rows if r["year_month"] <= end_month]
    if category and category != "All":
        rows = [r for r in rows if r["category"] == category]
    return rows


@app.get("/api/reports/sales.csv")
def export_sales_report_csv(
    start_month: Annotated[str | None, Query()] = None,
    end_month: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
) -> Response:
    """Download filtered monthly category sales report as CSV."""
    rows = _filter_monthly_category_rows(start_month, end_month, category)
    buf = io.StringIO()
    fieldnames = ["year_month", "category", "order_count", "units_sold", "revenue", "profit"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="ecommerce_sales_report.csv"'},
    )


@app.get("/api/reports/summary")
def export_analytics_summary(
    start_month: Annotated[str | None, Query()] = None,
    end_month: Annotated[str | None, Query()] = None,
    category: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Return a filtered analytics summary JSON payload for download or reporting."""
    snap = load_snapshot()
    rows = _filter_monthly_category_rows(start_month, end_month, category)
    total_rev = round(sum(float(r["revenue"]) for r in rows), 2)
    total_profit = round(sum(float(r["profit"]) for r in rows), 2)
    total_orders = sum(int(r["order_count"]) for r in rows)
    total_units = sum(int(r["units_sold"]) for r in rows)
    return {
        "filters": {
            "start_month": start_month or "all",
            "end_month": end_month or "all",
            "category": category or "All",
        },
        "filtered_totals": {
            "revenue": total_rev,
            "gross_profit": total_profit,
            "gross_margin_pct": round((total_profit / total_rev * 100.0) if total_rev else 0.0, 2),
            "orders": total_orders,
            "units_sold": total_units,
            "avg_order_value": round((total_rev / total_orders) if total_orders else 0.0, 2),
        },
        "ml_summary": snap["ml_metrics"],
        "inventory_summary": snap.get("inventory_analytics", {}).get("summary", {}),
        "rows": rows,
    }


@app.post("/api/assistant/ask")
def ask_assistant_serverless(req: AssistantRequest) -> dict[str, Any]:
    """Answer natural-language business questions strictly from verified snapshot data."""
    snap = load_snapshot()
    q = req.question.lower().strip()

    if any(k in q for k in ("inventory", "stock", "low stock", "out of stock", "fast moving", "slow moving")):
        inv = snap.get("inventory_analytics", {})
        s = inv.get("summary", {})
        prods = inv.get("products", [])
        low_rows = [p for p in prods if p["stock_status"] != "Healthy"]
        return {
            "question": req.question,
            "intent": "inventory_health",
            "answer": (
                f"Inventory spans **{s.get('total_skus', 0)}** SKUs (**{s.get('total_stock_units', 0):,}** units, "
                f"cost value **${s.get('total_inventory_cost_value', 0):,.2f}**): "
                f"**{s.get('low_stock_count', 0)}** Low-stock, **{s.get('out_of_stock_count', 0)}** Out-of-stock, "
                f"and **{s.get('fast_moving_count', 0)}** Fast-moving items."
            ),
            "data": (low_rows or prods)[:20],
        }

    if any(k in q for k in ("clv", "lifetime", "new vs returning", "retention", "repeat")):
        ca = snap.get("customer_analytics", {})
        clv = ca.get("clv_summary", {})
        return {
            "question": req.question,
            "intent": "customer_lifetime_retention",
            "answer": (
                f"Average CLV is **${clv.get('avg_clv', 0):,.2f}** (median **${clv.get('median_clv', 0):,.2f}**). "
                f"Repeat purchase rate is **{clv.get('repeat_purchase_rate_pct', 0)}%** "
                f"({clv.get('repeat_customers', 0)} repeat vs {clv.get('one_time_customers', 0)} one-time customers)."
            ),
            "data": ca.get("clv_by_tier", []),
        }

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
                f"**${meta['forecast_total_revenue']:,.2f}** (avg **${meta['forecast_avg_daily_revenue']:,.2f}/day**) "
                f"with 95% empirical confidence intervals."
            ),
            "data": fc,
        }

    if any(k in q for k in ("churn", "at risk", "attrition")):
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
            "data": ch["high_risk_customers"][:20],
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

    if any(k in q for k in ("category", "categories")):
        cats = snap.get("category_performance", [])
        top = cats[0]
        return {
            "question": req.question,
            "intent": "category_performance",
            "answer": (
                f"Top category is **{top['category']}** with **${top['total_revenue']:,.2f}** revenue "
                f"({top['revenue_share_pct']}% share, {top['margin_pct']}% margin)."
            ),
            "data": cats,
        }

    if any(k in q for k in ("product", "best selling", "top")):
        prods = snap["top_products"][:15]
        top = prods[0]
        return {
            "question": req.question,
            "intent": "top_products",
            "answer": (
                f"Top product is **{top['product_name']}** ({top['category']}) generating "
                f"**${top['total_revenue']:,.2f}** across **{top['total_units_sold']}** units."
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

    if any(k in q for k in ("month", "trend", "growth", "weekly", "daily")):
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
    aov = kpi.get("avg_order_value", kpi.get("average_order_value", 0.0))
    return {
        "question": req.question,
        "intent": "executive_kpis",
        "answer": (
            f"Platform totals: **${kpi['total_realized_revenue']:,.2f}** realized revenue across "
            f"**{int(kpi['realized_orders']):,}** realized orders ({int(kpi.get('total_customers', 0)):,} customers, "
            f"{int(kpi.get('total_products', 0)):,} products), gross profit **${kpi['total_gross_profit']:,.2f}** "
            f"({kpi['gross_margin_pct']}% margin), and AOV **${aov:,.2f}**."
        ),
        "data": [kpi],
    }
