"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChurnPredictionRequest(BaseModel):
    """Input features required to score a customer's churn risk."""

    age: int = Field(ge=18, le=100)
    region: str
    acquisition_channel: str
    loyalty_tier: str
    tenure_days: int = Field(ge=1)
    recency_days: int = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary: float = Field(ge=0.0)
    avg_order_value: float = Field(ge=0.0)
    avg_discount_pct: float = Field(ge=0.0, le=1.0)
    avg_delivery_days: float = Field(ge=1.0, le=30.0)
    return_cancel_rate: float = Field(ge=0.0, le=1.0)
    category_diversity: int = Field(ge=1)
    total_items: int = Field(ge=1)
    order_rate_per_month: float = Field(ge=0.0)


class ChurnPredictionResponse(BaseModel):
    """Single-customer churn prediction payload."""

    model_name: str
    churn_probability: float
    churn_risk_tier: str


class AssistantQueryRequest(BaseModel):
    """Natural-language question submitted to the AI Business Assistant."""

    question: str = Field(min_length=2, max_length=500)


class AssistantQueryResponse(BaseModel):
    """Data-grounded AI Business Assistant response."""

    question: str
    intent: str
    answer: str
    data: list[dict[str, Any]]
    sql_used: str | None = None
