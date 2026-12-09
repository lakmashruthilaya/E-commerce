"""Tests for ETL cleaning, anomaly resolution, and EDA generation."""

from __future__ import annotations

from pathlib import Path

from src.data_generation.generator import GeneratorConfig, generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.etl.eda import run_eda_pipeline
from src.utils.io_helpers import load_dataframe


def test_etl_cleaning_and_eda_end_to_end(tmp_path: Path) -> None:
    """Cleaning pipeline should remove duplicates/anomalies and EDA should build charts."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"

    cfg = GeneratorConfig(num_customers=150, num_products=30, num_orders=750, random_seed=11)
    generate_all_datasets(config=cfg, output_dir=raw_dir)

    clean_report = run_cleaning_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        report_path=reports_dir / "cleaning_report.json",
    )

    assert clean_report["customers"]["duplicates_removed"] > 0
    assert clean_report["orders"]["duplicates_removed"] > 0
    assert clean_report["orders"]["invalid_qty_removed"] > 0

    cust = load_dataframe(proc_dir / "customers_clean.parquet")
    prod = load_dataframe(proc_dir / "products_clean.parquet")
    orders = load_dataframe(proc_dir / "orders_clean.parquet")
    payments = load_dataframe(proc_dir / "payments_clean.parquet")

    assert cust["customer_id"].is_unique
    assert prod["product_id"].is_unique
    assert orders["order_id"].is_unique
    assert payments["payment_id"].is_unique
    assert (orders["quantity"] > 0).all()
    assert orders["discount_pct"].between(0.0, 0.60).all()
    assert payments["order_id"].isin(orders["order_id"]).all()

    eda_summary = run_eda_pipeline(processed_dir=proc_dir, reports_dir=reports_dir)
    assert eda_summary["kpis"]["total_realized_revenue"] > 0
    for chart_path_str in eda_summary["chart_paths"].values():
        assert Path(chart_path_str).exists()
