"""Power BI star-schema and ML insight CSV exporter."""

from __future__ import annotations

from pathlib import Path

from config.settings import get_settings
from src.utils.io_helpers import load_dataframe, save_dataframe
from src.utils.logger import get_logger
from src.warehouse.local_sql_runner import LocalWarehouseRunner

logger = get_logger(__name__)


def export_powerbi_datasets(
    db_path: Path | None = None,
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
    exports_dir: Path | None = None,
) -> dict[str, Path]:
    """Export clean star-schema tables and ML outputs for Power BI Desktop."""
    settings = get_settings()
    runner = LocalWarehouseRunner(db_path=db_path or settings.paths.duckdb_path)
    proc_dir = processed_dir or settings.paths.data_processed_dir
    rpt_dir = reports_dir or settings.paths.models_reports_dir
    out_dir = exports_dir or settings.paths.data_exports_dir

    exported: dict[str, Path] = {}
    star_tables = [
        "DIM_CUSTOMER",
        "DIM_PRODUCT",
        "DIM_DATE",
        "DIM_PAYMENT_METHOD",
        "FACT_ORDERS",
        "FACT_PAYMENTS",
    ]
    for table in star_tables:
        df = runner.run_query(f"SELECT * FROM {table}")
        exported[table.lower()] = save_dataframe(df, out_dir / f"{table.lower()}.csv")

    churn_path = proc_dir / "customer_churn_scores.parquet"
    seg_path = proc_dir / "customer_segments.parquet"
    if churn_path.exists() and seg_path.exists():
        churn_df = load_dataframe(churn_path)
        seg_df = load_dataframe(seg_path)[["customer_id", "cluster_id", "segment_name"]]
        insights = churn_df.merge(seg_df, on="customer_id", how="left")
        exported["ml_customer_insights"] = save_dataframe(
            insights, out_dir / "ml_customer_insights.csv"
        )

    fc_path = rpt_dir / "forecast_30d.csv"
    if fc_path.exists():
        fc_df = load_dataframe(fc_path)
        exported["ml_sales_forecast_30d"] = save_dataframe(
            fc_df, out_dir / "ml_sales_forecast_30d.csv"
        )

    logger.info("Exported %d Power BI datasets to %s", len(exported), out_dir)
    return exported
