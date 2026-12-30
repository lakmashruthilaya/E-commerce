"""FastAPI service exposing BI KPIs, ML predictions, and the AI Business Assistant."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from config.settings import get_settings
from src.ai_assistant.assistant import BusinessAssistant
from src.api.schemas import (
    AssistantQueryRequest,
    AssistantQueryResponse,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
)
from src.ml.churn import predict_single_customer_churn
from src.utils.exceptions import EcommercePlatformError
from src.utils.io_helpers import load_dataframe, load_json
from src.utils.logger import get_logger
from src.warehouse.local_sql_runner import LocalWarehouseRunner

logger = get_logger(__name__)

app = FastAPI(
    title="AI-Powered E-Commerce BI & Predictive Analytics API",
    version="1.0.0",
    description="REST endpoints for star-schema SQL KPIs, ML forecasting/churn/segmentation, and AI Q&A.",
)


def _get_runner() -> LocalWarehouseRunner:
    return LocalWarehouseRunner()


def _get_assistant() -> BusinessAssistant:
    return BusinessAssistant()


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    settings = get_settings()
    return {"status": "ok", "environment": settings.app_env}


@app.get("/analytics/kpis")
def get_executive_kpis() -> dict[str, Any]:
    """Return top-line warehouse KPIs."""
    try:
        df = _get_runner().run_named_query("executive_kpis")
        return {"kpis": df.iloc[0].to_dict()}
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/monthly-trend")
def get_monthly_trend() -> list[dict[str, Any]]:
    """Return monthly revenue, profit, MoM growth, and cumulative revenue."""
    try:
        df = _get_runner().run_named_query("monthly_revenue_growth")
        return df.fillna(0.0).to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/top-products")
def get_top_products() -> list[dict[str, Any]]:
    """Return top 3 products per category ranked via DENSE_RANK()."""
    try:
        df = _get_runner().run_named_query("top_products_by_category")
        return df.to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/regions")
def get_regional_performance() -> list[dict[str, Any]]:
    """Return revenue and share by region and loyalty tier."""
    try:
        df = _get_runner().run_named_query("regional_loyalty_performance")
        return df.to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/payment-methods")
def get_payment_methods() -> list[dict[str, Any]]:
    """Return payment volume, fees, failure rate, and refund rate by method."""
    try:
        df = _get_runner().run_named_query("payment_method_health")
        return df.to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/weekly-trend")
def get_weekly_trend() -> list[dict[str, Any]]:
    """Return weekly revenue and 4-week rolling average."""
    try:
        df = _get_runner().run_named_query("weekly_revenue_trend")
        return df.fillna(0.0).to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/categories")
def get_category_performance() -> list[dict[str, Any]]:
    """Return category-wise revenue, gross profit, margin %, and share %."""
    try:
        df = _get_runner().run_named_query("category_performance")
        return df.to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/inventory")
def get_inventory_health() -> list[dict[str, Any]]:
    """Return product stock levels, 30-day velocity, and days of supply."""
    try:
        df = _get_runner().run_named_query("inventory_health")
        return df.to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/analytics/new-vs-returning")
def get_new_vs_returning() -> list[dict[str, Any]]:
    """Return monthly new vs returning customer counts and revenue."""
    try:
        df = _get_runner().run_named_query("new_vs_returning_monthly")
        return df.fillna(0.0).to_dict(orient="records")
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.get("/ml/forecast/backtest")
def get_forecast_backtest() -> list[dict[str, Any]]:
    """Return test-set actual vs predicted revenue backtest rows."""
    settings = get_settings()
    path = settings.paths.models_reports_dir / "forecast_backtest.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Forecast backtest CSV not found.")
    return load_dataframe(path).to_dict(orient="records")


@app.get("/ml/metrics")
def get_ml_metrics() -> dict[str, Any]:
    """Return real computed evaluation metrics for all ML pipelines."""
    settings = get_settings()
    path = settings.paths.models_reports_dir / "ml_metrics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="ML metrics file not found. Run ML pipeline first.")
    return load_json(path)


@app.get("/ml/forecast")
def get_sales_forecast() -> list[dict[str, Any]]:
    """Return the 30-day forward daily revenue forecast."""
    settings = get_settings()
    path = settings.paths.models_reports_dir / "forecast_30d.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Forecast CSV not found. Run ML pipeline first.")
    return load_dataframe(path).to_dict(orient="records")


@app.get("/ml/segments")
def get_customer_segments() -> list[dict[str, Any]]:
    """Return aggregated RFM cluster profiles."""
    settings = get_settings()
    path = settings.paths.data_processed_dir / "customer_segments.parquet"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Customer segments not found.")
    df = load_dataframe(path)
    profile = (
        df.groupby("segment_name", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .round(2)
    )
    return profile.to_dict(orient="records")


@app.get("/ml/churn/high-risk")
def get_high_risk_customers(limit: int = 25) -> list[dict[str, Any]]:
    """Return highest churn-risk customers scored by the trained classifier."""
    settings = get_settings()
    path = settings.paths.data_processed_dir / "customer_churn_scores.parquet"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Customer churn scores not found.")
    df = load_dataframe(path)
    return df.sort_values("churn_probability", ascending=False).head(limit).round(3).to_dict(
        orient="records"
    )


@app.post("/ml/predict-churn", response_model=ChurnPredictionResponse)
def predict_churn(request: ChurnPredictionRequest) -> ChurnPredictionResponse:
    """Predict churn probability for a single customer feature vector."""
    try:
        result = predict_single_customer_churn(request.model_dump())
        return ChurnPredictionResponse(**result)
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=500, detail=exc.to_dict()) from exc


@app.post("/assistant/ask", response_model=AssistantQueryResponse)
def ask_assistant(request: AssistantQueryRequest) -> AssistantQueryResponse:
    """Ask the AI Business Assistant a natural-language question over project data."""
    try:
        res = _get_assistant().ask(request.question)
        return AssistantQueryResponse(
            question=res.question,
            intent=res.intent,
            answer=res.answer,
            data=res.data,
            sql_used=res.sql_used,
        )
    except EcommercePlatformError as exc:
        raise HTTPException(status_code=400, detail=exc.to_dict()) from exc
