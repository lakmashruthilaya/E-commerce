"""Export a lightweight JSON snapshot for serverless Vercel FastAPI & web UI hosting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.settings import get_settings
from src.utils.io_helpers import load_dataframe, load_json, save_json
from src.warehouse.local_sql_runner import LocalWarehouseRunner


def export_vercel_snapshot(output_path: Path | None = None) -> Path:
    """Build ``api/snapshot.json`` from real verified warehouse and ML artifacts."""
    settings = get_settings()
    runner = LocalWarehouseRunner()

    kpis = runner.run_named_query("executive_kpis").iloc[0].to_dict()
    monthly = runner.run_named_query("monthly_revenue_growth").fillna(0.0).to_dict(orient="records")
    top_products = runner.run_query(
        """
        SELECT p.category, p.product_name,
               SUM(o.quantity) AS units_sold,
               ROUND(SUM(o.realized_revenue), 2) AS total_revenue,
               ROUND(SUM(o.gross_profit), 2) AS total_profit
        FROM FACT_ORDERS o
        INNER JOIN DIM_PRODUCT p ON o.product_id = p.product_id
        WHERE o.is_realized_sale = TRUE
        GROUP BY p.category, p.product_name
        ORDER BY total_revenue DESC
        LIMIT 15
        """
    ).to_dict(orient="records")
    regions = runner.run_named_query("regional_loyalty_performance").to_dict(orient="records")
    payments = runner.run_named_query("payment_method_health").to_dict(orient="records")

    ml_metrics = load_json(settings.paths.models_reports_dir / "ml_metrics.json")
    forecast_30d = load_dataframe(settings.paths.models_reports_dir / "forecast_30d.csv").to_dict(
        orient="records"
    )

    churn_df = load_dataframe(settings.paths.data_processed_dir / "customer_churn_scores.parquet")
    churn_tiers = churn_df["churn_risk_tier"].value_counts().to_dict()
    high_risk = (
        churn_df.loc[churn_df["churn_risk_tier"] == "High"]
        .sort_values("churn_probability", ascending=False)
        .head(20)[
            [
                "customer_id",
                "region",
                "loyalty_tier",
                "recency_days",
                "frequency",
                "monetary",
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

    # Strip local absolute filesystem paths from ml_metrics before committing to GitHub/Vercel
    clean_ml: dict[str, Any] = {
        "forecasting": {
            k: v
            for k, v in ml_metrics["forecasting"].items()
            if not str(k).endswith("_path")
        },
        "churn": {
            k: v
            for k, v in ml_metrics["churn"].items()
            if not str(k).endswith("_path")
        },
        "segmentation": {
            k: v
            for k, v in ml_metrics["segmentation"].items()
            if not str(k).endswith("_path")
        },
    }

    snapshot = {
        "kpis": kpis,
        "monthly_trend": monthly,
        "top_products": top_products,
        "regions": regions,
        "payment_methods": payments,
        "ml_metrics": clean_ml,
        "forecast_30d": forecast_30d,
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
