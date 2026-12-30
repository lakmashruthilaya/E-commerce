"""Master end-to-end orchestration script for the E-Commerce BI & Predictive Platform.

Runs:
1. Synthetic e-commerce dataset generation
2. Data cleaning and validation
3. Automated EDA summary and diagnostic charts
4. Local DuckDB star-schema warehouse build and SQL query verification
5. ML pipelines (Sales Forecasting, Customer Churn, RFM Segmentation)
6. Power BI star-schema and ML insight exports
"""

from __future__ import annotations

import json
import time
from typing import Any

from src.data_generation.generator import generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.etl.eda import run_eda_pipeline
from src.etl.powerbi_exporter import export_powerbi_datasets
from src.etl.vercel_snapshot import export_vercel_snapshot
from src.ml.evaluate import run_all_ml_pipelines
from src.utils.logger import get_logger
from src.warehouse.local_sql_runner import LocalWarehouseRunner

logger = get_logger(__name__)


def run_full_platform_pipeline() -> dict[str, Any]:
    """Execute the entire data engineering, warehouse, ML, and export pipeline."""
    start_time = time.perf_counter()
    logger.info("Starting full E-Commerce BI & Predictive Analytics pipeline")

    raw_paths = generate_all_datasets()
    cleaning_report = run_cleaning_pipeline()
    eda_summary = run_eda_pipeline()

    warehouse = LocalWarehouseRunner()
    warehouse_counts = warehouse.build_star_schema()
    sql_results = warehouse.run_all_named_queries()

    ml_metrics = run_all_ml_pipelines()
    export_paths = export_powerbi_datasets()
    snapshot_path = export_vercel_snapshot()

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    summary = {
        "elapsed_seconds": elapsed_sec,
        "raw_files": {k: str(v) for k, v in raw_paths.items()},
        "cleaning_report": cleaning_report,
        "eda_kpis": eda_summary["kpis"],
        "warehouse_table_rows": warehouse_counts,
        "sql_queries_executed": {k: len(df) for k, df in sql_results.items()},
        "ml_summary": {
            "forecasting_best_model": ml_metrics["forecasting"]["best_model"],
            "forecasting_metrics": ml_metrics["forecasting"]["models"][
                ml_metrics["forecasting"]["best_model"]
            ],
            "forecast_30d_total": ml_metrics["forecasting"]["forecast_total_revenue"],
            "churn_best_model": ml_metrics["churn"]["best_model"],
            "churn_metrics": ml_metrics["churn"]["models"][ml_metrics["churn"]["best_model"]],
            "segmentation_best_k": ml_metrics["segmentation"]["best_k"],
            "segmentation_silhouette": ml_metrics["segmentation"]["best_silhouette"],
        },
        "powerbi_exports": {k: str(v) for k, v in export_paths.items()},
        "vercel_snapshot": str(snapshot_path),
    }
    logger.info("Full pipeline completed in %.2fs", elapsed_sec)
    return summary


if __name__ == "__main__":
    result = run_full_platform_pipeline()
    print(json.dumps(result, indent=2, default=str))
