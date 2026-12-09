"""Tests for Power BI exporter and Streamlit dashboard loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data_generation.generator import GeneratorConfig, generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.etl.powerbi_exporter import export_powerbi_datasets
from src.ml.evaluate import run_all_ml_pipelines
from src.warehouse.local_sql_runner import LocalWarehouseRunner


def test_powerbi_exporter_and_dashboard_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Power BI exporter should emit star schema + ML CSVs and dashboard loader should load them."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    rpt_dir = tmp_path / "reports"
    exp_dir = tmp_path / "exports"
    db_path = tmp_path / "pbi_test.duckdb"

    cfg = GeneratorConfig(num_customers=180, num_products=24, num_orders=1100, random_seed=55)
    generate_all_datasets(config=cfg, output_dir=raw_dir)
    run_cleaning_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, report_path=rpt_dir / "clean.json")
    LocalWarehouseRunner(db_path=db_path).build_star_schema(processed_dir=proc_dir)
    run_all_ml_pipelines(processed_dir=proc_dir, artifacts_dir=art_dir, reports_dir=rpt_dir)

    exported = export_powerbi_datasets(
        db_path=db_path, processed_dir=proc_dir, reports_dir=rpt_dir, exports_dir=exp_dir
    )
    expected_keys = {
        "dim_customer",
        "dim_product",
        "dim_date",
        "dim_payment_method",
        "fact_orders",
        "fact_payments",
        "ml_customer_insights",
        "ml_sales_forecast_30d",
    }
    assert expected_keys == set(exported.keys())
    for p in exported.values():
        assert p.exists() and p.stat().st_size > 0

    from config.settings import get_settings
    from src.dashboard.app import load_dashboard_data

    settings = get_settings()
    monkeypatch.setattr(settings.paths, "duckdb_path", db_path)
    monkeypatch.setattr(settings.paths, "data_processed_dir", proc_dir)
    monkeypatch.setattr(settings.paths, "models_reports_dir", rpt_dir)

    load_dashboard_data.clear()
    dash_data = load_dashboard_data()
    assert dash_data["kpis"]["total_realized_revenue"] > 0
    assert len(dash_data["forecast_df"]) == settings.ml.forecast_horizon_days
