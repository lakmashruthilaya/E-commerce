"""Tests for the star-schema builder, advanced SQL queries, and Snowflake client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config.settings import SnowflakeSettings
from src.data_generation.generator import GeneratorConfig, generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.utils.exceptions import WarehouseConnectionError
from src.warehouse.local_sql_runner import LocalWarehouseRunner
from src.warehouse.snowflake_client import SnowflakeClient


def test_local_star_schema_and_advanced_sql_queries(tmp_path: Path) -> None:
    """Building star schema and running all advanced CTE/window SQL queries should succeed."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = tmp_path / "test_dw.duckdb"

    cfg = GeneratorConfig(num_customers=100, num_products=24, num_orders=500, random_seed=19)
    generate_all_datasets(config=cfg, output_dir=raw_dir)
    run_cleaning_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, report_path=tmp_path / "clean.json")

    runner = LocalWarehouseRunner(db_path=db_path)
    counts = runner.build_star_schema(processed_dir=proc_dir)
    assert counts["DIM_CUSTOMER"] == 100
    assert counts["DIM_PRODUCT"] == 24
    assert counts["FACT_ORDERS"] > 450
    assert counts["DIM_DATE"] > 0

    results = runner.run_all_named_queries()
    expected_queries = {
        "executive_kpis",
        "monthly_revenue_growth",
        "daily_rolling_revenue",
        "top_products_by_category",
        "regional_loyalty_performance",
        "rfm_customer_ranking",
        "payment_method_health",
    }
    assert expected_queries.issubset(set(results.keys()))
    for name, df in results.items():
        assert len(df) > 0, f"Expected non-empty results for SQL query {name}"

    kpis = results["executive_kpis"].iloc[0]
    assert kpis["total_realized_revenue"] > 0
    assert kpis["gross_margin_pct"] > 0


def test_snowflake_client_unconfigured_raises_and_mocked_query_works() -> None:
    """SnowflakeClient should reject placeholder config and work cleanly with mocked connector."""
    unconfigured = SnowflakeClient(SnowflakeSettings())
    with pytest.raises(WarehouseConnectionError):
        unconfigured.validate_configuration()

    valid_cfg = SnowflakeSettings(account="acc", user="usr", password="pwd")
    client = SnowflakeClient(valid_cfg)

    mock_cursor = MagicMock()
    mock_cursor.description = [("TOTAL_REVENUE",)]
    mock_cursor.fetchall.return_value = [(12345.67,)]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor

    with patch("src.warehouse.snowflake_client.snowflake.connector.connect", return_value=mock_conn):
        df = client.execute_query("SELECT 12345.67 AS TOTAL_REVENUE")

    assert list(df.columns) == ["total_revenue"]
    assert float(df.iloc[0]["total_revenue"]) == 12345.67
