"""Exploratory Data Analysis (EDA) metrics and publication-ready visual diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config.settings import get_settings
from src.utils.io_helpers import load_dataframe, save_json
from src.utils.logger import get_logger

matplotlib.use("Agg")
logger = get_logger(__name__)


def compute_eda_summary(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    payments_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute core descriptive statistics, category/region KPIs, and correlations."""
    merged = orders_df.merge(
        customers_df[["customer_id", "region", "loyalty_tier", "acquisition_channel"]],
        on="customer_id",
        how="left",
    ).merge(
        products_df[["product_id", "category", "subcategory"]],
        on="product_id",
        how="left",
    )

    realized = merged.loc[merged["is_realized_sale"]].copy()
    total_orders = len(orders_df)
    total_realized_orders = len(realized)
    total_revenue = float(realized["realized_revenue"].sum())
    total_profit = float(realized["gross_profit"].sum())
    aov = float(realized["realized_revenue"].mean()) if total_realized_orders else 0.0

    monthly = (
        realized.assign(year_month=realized["order_timestamp"].dt.to_period("M").astype(str))
        .groupby("year_month", as_index=False)
        .agg(
            revenue=("realized_revenue", "sum"),
            orders=("order_id", "count"),
            profit=("gross_profit", "sum"),
        )
        .sort_values("year_month")
    )

    by_category = (
        realized.groupby("category", as_index=False)
        .agg(
            revenue=("realized_revenue", "sum"),
            profit=("gross_profit", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "count"),
        )
        .sort_values("revenue", ascending=False)
    )
    by_category["margin_pct"] = (by_category["profit"] / by_category["revenue"] * 100.0).round(2)

    by_region = (
        realized.groupby("region", as_index=False)
        .agg(
            revenue=("realized_revenue", "sum"),
            orders=("order_id", "count"),
            unique_customers=("customer_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
    )

    payment_summary = (
        payments_df.groupby("payment_method", as_index=False)
        .agg(
            transactions=("payment_id", "count"),
            amount_paid=("amount_paid", "sum"),
            refunded=("refunded_amount", "sum"),
        )
        .sort_values("amount_paid", ascending=False)
    )

    status_counts = orders_df["order_status"].value_counts().to_dict()
    corr_cols = ["quantity", "unit_price", "discount_pct", "shipping_cost", "delivery_days", "net_sales"]
    corr_matrix = orders_df[corr_cols].corr().round(3).to_dict()

    return {
        "kpis": {
            "total_customers": len(customers_df),
            "active_ordering_customers": int(orders_df["customer_id"].nunique()),
            "total_products": len(products_df),
            "total_orders": int(total_orders),
            "realized_orders": int(total_realized_orders),
            "total_realized_revenue": round(total_revenue, 2),
            "total_gross_profit": round(total_profit, 2),
            "gross_margin_pct": round((total_profit / total_revenue * 100.0) if total_revenue else 0.0, 2),
            "average_order_value": round(aov, 2),
            "return_or_cancel_rate_pct": round(
                ((total_orders - total_realized_orders) / total_orders * 100.0) if total_orders else 0.0,
                2,
            ),
            "date_min": str(orders_df["order_timestamp"].min().date()),
            "date_max": str(orders_df["order_timestamp"].max().date()),
        },
        "order_status_breakdown": {str(k): int(v) for k, v in status_counts.items()},
        "monthly_revenue": monthly.round(2).to_dict(orient="records"),
        "category_performance": by_category.round(2).to_dict(orient="records"),
        "regional_performance": by_region.round(2).to_dict(orient="records"),
        "payment_methods": payment_summary.round(2).to_dict(orient="records"),
        "numeric_correlations": corr_matrix,
    }


def generate_eda_charts(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    eda_dir: Path,
) -> dict[str, Path]:
    """Generate and save Matplotlib/Seaborn EDA diagnostic charts."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    merged = orders_df.merge(
        customers_df[["customer_id", "region", "loyalty_tier"]], on="customer_id", how="left"
    ).merge(products_df[["product_id", "category"]], on="product_id", how="left")
    realized = merged.loc[merged["is_realized_sale"]].copy()

    saved_charts: dict[str, Path] = {}

    # 1. Monthly Revenue & Gross Profit Trend
    monthly = (
        realized.assign(year_month=realized["order_timestamp"].dt.to_period("M").astype(str))
        .groupby("year_month", as_index=False)[["realized_revenue", "gross_profit"]]
        .sum()
        .sort_values("year_month")
    )
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(monthly["year_month"], monthly["realized_revenue"], marker="o", label="Realized Revenue ($)")
    ax.plot(monthly["year_month"], monthly["gross_profit"], marker="s", label="Gross Profit ($)")
    ax.set_title("Monthly Revenue and Gross Profit Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("USD ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    p1 = eda_dir / "monthly_revenue_trend.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_charts["monthly_revenue_trend"] = p1

    # 2. Category Revenue Bar Chart
    cat_df = (
        realized.groupby("category", as_index=False)["realized_revenue"]
        .sum()
        .sort_values("realized_revenue", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(cat_df["category"], cat_df["realized_revenue"], color="#2563eb")
    ax.set_title("Realized Revenue by Product Category")
    ax.set_xlabel("Revenue ($)")
    fig.tight_layout()
    p2 = eda_dir / "category_revenue.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_charts["category_revenue"] = p2

    # 3. Regional Revenue Breakdown
    reg_df = (
        realized.groupby("region", as_index=False)["realized_revenue"]
        .sum()
        .sort_values("realized_revenue", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=reg_df, x="region", y="realized_revenue", hue="region", legend=False, ax=ax)
    ax.set_title("Realized Revenue by Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Revenue ($)")
    fig.tight_layout()
    p3 = eda_dir / "regional_revenue.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_charts["regional_revenue"] = p3

    # 4. Payment Method Breakdown
    pm_df = (
        payments_df.groupby("payment_method", as_index=False)["amount_paid"]
        .sum()
        .sort_values("amount_paid", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=pm_df, x="payment_method", y="amount_paid", hue="payment_method", legend=False, ax=ax)
    ax.set_title("Payment Volume by Method")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Amount Paid ($)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    p4 = eda_dir / "payment_method_breakdown.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_charts["payment_method_breakdown"] = p4

    # 5. Numeric Correlation Heatmap
    corr_cols = ["quantity", "unit_price", "discount_pct", "shipping_cost", "delivery_days", "net_sales"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(orders_df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Order Feature Correlation Matrix")
    fig.tight_layout()
    p5 = eda_dir / "numeric_correlation_heatmap.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_charts["numeric_correlation_heatmap"] = p5

    return saved_charts


def run_eda_pipeline(
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run statistical EDA and generate diagnostic charts from cleaned datasets."""
    settings = get_settings()
    src_dir = processed_dir or settings.paths.data_processed_dir
    out_reports = reports_dir or settings.paths.models_reports_dir
    eda_dir = out_reports / "eda"

    customers_df = load_dataframe(src_dir / "customers_clean.parquet")
    products_df = load_dataframe(src_dir / "products_clean.parquet")
    orders_df = load_dataframe(src_dir / "orders_clean.parquet")
    payments_df = load_dataframe(src_dir / "payments_clean.parquet")

    summary = compute_eda_summary(customers_df, products_df, orders_df, payments_df)
    charts = generate_eda_charts(customers_df, products_df, orders_df, payments_df, eda_dir)
    summary["chart_paths"] = {k: str(v) for k, v in charts.items()}

    save_json(summary, eda_dir / "eda_summary.json")
    logger.info("EDA summary and %d charts saved to %s", len(charts), eda_dir)
    return summary
