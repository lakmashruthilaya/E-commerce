"""Export a compact, real-data JSON snapshot for Vercel serverless BI & ML hosting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import get_settings
from src.utils.io_helpers import load_dataframe, load_json, save_json
from src.warehouse.local_sql_runner import LocalWarehouseRunner


def _classify_stock_status(stock_qty: int, days_of_supply: float) -> str:
    if stock_qty <= 0:
        return "Out of Stock"
    if stock_qty <= 60 or days_of_supply <= 30.0:
        return "Low Stock"
    return "Healthy"


def export_vercel_snapshot(output_path: Path | None = None) -> Path:
    """Build ``api/snapshot.json`` from real verified warehouse and ML artifacts."""
    settings = get_settings()
    runner = LocalWarehouseRunner()

    kpis = runner.run_named_query("executive_kpis").iloc[0].to_dict()
    monthly_df = runner.run_named_query("monthly_revenue_growth").fillna(0.0)
    kpis["revenue_growth_pct"] = (
        round(float(monthly_df.iloc[-1]["mom_growth_pct"]), 2) if len(monthly_df) > 1 else 0.0
    )
    if len(monthly_df) >= 24:
        recent_12 = float(monthly_df.iloc[-12:]["monthly_revenue"].sum())
        prior_12 = float(monthly_df.iloc[-24:-12]["monthly_revenue"].sum())
        kpis["yoy_growth_pct"] = (
            round((recent_12 - prior_12) / prior_12 * 100.0, 2) if prior_12 > 0 else 0.0
        )
    else:
        kpis["yoy_growth_pct"] = kpis["revenue_growth_pct"]

    daily_df = runner.run_named_query("daily_rolling_revenue").fillna(0.0)
    daily_df["order_date"] = pd.to_datetime(daily_df["order_date"]).dt.strftime("%Y-%m-%d")

    weekly_df = runner.run_named_query("weekly_revenue_trend").fillna(0.0)
    weekly_df["week_start"] = pd.to_datetime(weekly_df["week_start"]).dt.strftime("%Y-%m-%d")

    category_df = runner.run_named_query("category_performance").fillna(0.0)

    monthly_cat_df = runner.run_query(
        """
        SELECT
            d.year_month,
            p.category,
            COUNT(o.order_id) AS order_count,
            SUM(o.quantity) AS units_sold,
            ROUND(SUM(o.realized_revenue), 2) AS revenue,
            ROUND(SUM(o.gross_profit), 2) AS profit
        FROM FACT_ORDERS o
        INNER JOIN DIM_DATE d ON o.date_key = d.date_key
        INNER JOIN DIM_PRODUCT p ON o.product_id = p.product_id
        WHERE o.is_realized_sale = TRUE
        GROUP BY d.year_month, p.category
        ORDER BY d.year_month, p.category
        """
    )

    # Full product catalog & inventory health
    inv_df = runner.run_query(
        """
        WITH max_dt AS (
            SELECT MAX(order_date) AS max_order_date FROM FACT_ORDERS
        ),
        prod_sales AS (
            SELECT
                o.product_id,
                SUM(CASE WHEN o.is_realized_sale THEN o.quantity ELSE 0 END) AS total_units_sold,
                SUM(
                    CASE
                        WHEN o.is_realized_sale AND o.order_date >= m.max_order_date - INTERVAL '30 days'
                        THEN o.quantity
                        ELSE 0
                    END
                ) AS units_sold_30d,
                ROUND(SUM(CASE WHEN o.is_realized_sale THEN o.realized_revenue ELSE 0 END), 2) AS total_revenue,
                ROUND(SUM(CASE WHEN o.is_realized_sale THEN o.gross_profit ELSE 0 END), 2) AS total_profit
            FROM FACT_ORDERS o
            CROSS JOIN max_dt m
            GROUP BY o.product_id
        )
        SELECT
            p.product_id,
            p.product_name,
            p.category,
            p.subcategory,
            p.supplier,
            p.unit_cost,
            p.unit_price,
            p.stock_qty,
            ROUND(p.stock_qty * p.unit_cost, 2) AS inventory_cost_value,
            COALESCE(s.total_units_sold, 0) AS total_units_sold,
            COALESCE(s.units_sold_30d, 0) AS units_sold_30d,
            ROUND(COALESCE(s.units_sold_30d, 0) / 30.0, 2) AS avg_daily_units,
            CASE
                WHEN COALESCE(s.units_sold_30d, 0) = 0 THEN 999.0
                ELSE ROUND(p.stock_qty / (s.units_sold_30d / 30.0), 1)
            END AS days_of_supply,
            COALESCE(s.total_revenue, 0.0) AS total_revenue,
            COALESCE(s.total_profit, 0.0) AS total_profit
        FROM DIM_PRODUCT p
        LEFT JOIN prod_sales s ON p.product_id = s.product_id
        ORDER BY total_revenue DESC
        """
    )

    q_fast = float(inv_df["total_units_sold"].quantile(0.67)) if len(inv_df) else 0.0
    q_slow = float(inv_df["total_units_sold"].quantile(0.33)) if len(inv_df) else 0.0
    inv_df["stock_status"] = [
        _classify_stock_status(int(sq), float(dos))
        for sq, dos in zip(inv_df["stock_qty"], inv_df["days_of_supply"])
    ]
    inv_df["velocity_tier"] = inv_df["total_units_sold"].apply(
        lambda u: "Fast-Moving" if u >= q_fast else ("Slow-Moving" if u <= q_slow else "Steady")
    )

    inventory_summary = {
        "total_skus": len(inv_df),
        "total_stock_units": int(inv_df["stock_qty"].sum()),
        "total_inventory_cost_value": round(float(inv_df["inventory_cost_value"].sum()), 2),
        "low_stock_count": int((inv_df["stock_status"] == "Low Stock").sum()),
        "out_of_stock_count": int((inv_df["stock_status"] == "Out of Stock").sum()),
        "healthy_stock_count": int((inv_df["stock_status"] == "Healthy").sum()),
        "fast_moving_count": int((inv_df["velocity_tier"] == "Fast-Moving").sum()),
        "slow_moving_count": int((inv_df["velocity_tier"] == "Slow-Moving").sum()),
        "avg_days_of_supply": round(
            float(inv_df.loc[inv_df["days_of_supply"] < 999, "days_of_supply"].mean() or 0.0), 1
        ),
    }

    regions = runner.run_named_query("regional_loyalty_performance").to_dict(orient="records")
    payments = runner.run_named_query("payment_method_health").to_dict(orient="records")
    new_vs_ret_df = runner.run_named_query("new_vs_returning_monthly").fillna(0.0)

    # Customer CLV & Cohort Retention from warehouse
    cust_ltv_df = runner.run_query(
        """
        SELECT
            c.customer_id,
            c.loyalty_tier,
            c.region,
            COUNT(o.order_id) AS order_count,
            ROUND(SUM(o.realized_revenue), 2) AS lifetime_value,
            ROUND(SUM(o.gross_profit), 2) AS lifetime_profit,
            MIN(o.order_date) AS first_order_date,
            MAX(o.order_date) AS last_order_date
        FROM DIM_CUSTOMER c
        INNER JOIN FACT_ORDERS o ON c.customer_id = o.customer_id
        WHERE o.is_realized_sale = TRUE
        GROUP BY c.customer_id, c.loyalty_tier, c.region
        """
    )
    cust_ltv_df["is_repeat"] = cust_ltv_df["order_count"] > 1
    clv_summary = {
        "avg_clv": round(float(cust_ltv_df["lifetime_value"].mean()), 2),
        "median_clv": round(float(cust_ltv_df["lifetime_value"].median()), 2),
        "max_clv": round(float(cust_ltv_df["lifetime_value"].max()), 2),
        "repeat_customers": int(cust_ltv_df["is_repeat"].sum()),
        "one_time_customers": int((~cust_ltv_df["is_repeat"]).sum()),
        "repeat_purchase_rate_pct": round(float(cust_ltv_df["is_repeat"].mean() * 100.0), 2),
        "avg_orders_per_customer": round(float(cust_ltv_df["order_count"].mean()), 2),
    }
    clv_by_tier = (
        cust_ltv_df.groupby("loyalty_tier", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_clv=("lifetime_value", "mean"),
            avg_orders=("order_count", "mean"),
            total_clv=("lifetime_value", "sum"),
            repeat_rate_pct=("is_repeat", lambda s: s.mean() * 100.0),
        )
        .sort_values("avg_clv", ascending=False)
        .round(2)
        .to_dict(orient="records")
    )

    cust_ltv_df["cohort_month"] = pd.to_datetime(cust_ltv_df["first_order_date"]).dt.to_period("M").astype(str)
    cust_ltv_df["active_span_days"] = (
        pd.to_datetime(cust_ltv_df["last_order_date"]) - pd.to_datetime(cust_ltv_df["first_order_date"])
    ).dt.days
    retention_cohorts = (
        cust_ltv_df.groupby("cohort_month", as_index=False)
        .agg(
            cohort_size=("customer_id", "count"),
            repeat_buyers=("is_repeat", "sum"),
            retention_rate_pct=("is_repeat", lambda s: s.mean() * 100.0),
            retained_30d_plus=("active_span_days", lambda s: (s >= 30).mean() * 100.0),
            avg_cohort_clv=("lifetime_value", "mean"),
        )
        .sort_values("cohort_month")
        .tail(15)
        .round(2)
        .to_dict(orient="records")
    )

    ml_metrics = load_json(settings.paths.models_reports_dir / "ml_metrics.json")
    forecast_30d = load_dataframe(settings.paths.models_reports_dir / "forecast_30d.csv").to_dict(
        orient="records"
    )
    backtest_path = settings.paths.models_reports_dir / "forecast_backtest.csv"
    forecast_backtest = (
        load_dataframe(backtest_path).to_dict(orient="records") if backtest_path.exists() else []
    )

    churn_df = load_dataframe(settings.paths.data_processed_dir / "customer_churn_scores.parquet")
    churn_tiers = churn_df["churn_risk_tier"].value_counts().to_dict()
    high_risk = (
        churn_df.sort_values("churn_probability", ascending=False)
        .head(50)[
            [
                "customer_id",
                "region",
                "loyalty_tier",
                "recency_days",
                "frequency",
                "monetary",
                "return_cancel_rate",
                "churn_probability",
                "churn_risk_tier",
            ]
        ]
        .round(3)
        .to_dict(orient="records")
    )

    seg_df = load_dataframe(settings.paths.data_processed_dir / "customer_segments.parquet")
    segments = (
        seg_df.groupby("segment_name", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
        .round(2)
        .to_dict(orient="records")
    )

    clean_ml: dict[str, Any] = {
        section: {
            k: v
            for k, v in ml_metrics[section].items()
            if not str(k).endswith("_path")
        }
        for section in ("forecasting", "churn", "segmentation")
    }

    snapshot = {
        "kpis": kpis,
        "daily_trend": daily_df.to_dict(orient="records"),
        "weekly_trend": weekly_df.to_dict(orient="records"),
        "monthly_trend": monthly_df.to_dict(orient="records"),
        "category_performance": category_df.to_dict(orient="records"),
        "monthly_category_sales": monthly_cat_df.to_dict(orient="records"),
        "top_products": inv_df.to_dict(orient="records"),
        "regions": regions,
        "payment_methods": payments,
        "inventory_analytics": {
            "summary": inventory_summary,
            "products": inv_df.sort_values(["stock_qty", "units_sold_30d"], ascending=[True, False]).to_dict(
                orient="records"
            ),
        },
        "customer_analytics": {
            "new_vs_returning_monthly": new_vs_ret_df.to_dict(orient="records"),
            "clv_summary": clv_summary,
            "clv_by_tier": clv_by_tier,
            "retention_cohorts": retention_cohorts,
        },
        "ml_metrics": clean_ml,
        "forecast_30d": forecast_30d,
        "forecast_backtest": forecast_backtest,
        "churn_summary": {
            "total_scored": len(churn_df),
            "tier_counts": {str(k): int(v) for k, v in churn_tiers.items()},
            "high_risk_customers": high_risk,
        },
        "segments": segments,
    }

    target = output_path or (settings.paths.base_dir / "api" / "snapshot.json")
    return save_json(snapshot, target)


if __name__ == "__main__":
    path = export_vercel_snapshot()
    print(f"Exported Vercel snapshot to {path}")
