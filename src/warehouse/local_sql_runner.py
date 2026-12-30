"""Local DuckDB star-schema builder and analytical SQL runner.

Mirrors the Snowflake star schema locally so all DDL, joins, CTEs, and window
functions can be executed, tested, and served in fast local analytics workflows.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from config.settings import get_settings
from src.utils.exceptions import SQLQueryExecutionError, WarehouseConnectionError
from src.utils.io_helpers import load_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_dim_date(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Build a continuous calendar dimension covering the order date span."""
    min_date = pd.to_datetime(orders_df["order_date"]).min()
    max_date = pd.to_datetime(orders_df["order_date"]).max()
    dates = pd.date_range(start=min_date, end=max_date, freq="D")

    return pd.DataFrame(
        {
            "date_key": dates.strftime("%Y%m%d").astype(int),
            "full_date": dates.date,
            "year": dates.year,
            "quarter": dates.quarter,
            "month": dates.month,
            "month_name": dates.strftime("%b"),
            "year_month": dates.strftime("%Y-%m"),
            "day_of_week": dates.day_of_week,
            "day_name": dates.strftime("%A"),
            "is_weekend": dates.day_of_week >= 5,
        }
    )


def parse_named_sql_queries(sql_path: Path) -> dict[str, str]:
    """Parse ``-- QUERY_NAME: <name>`` sections from an analytical SQL file."""
    if not sql_path.exists():
        raise SQLQueryExecutionError("SQL analytics file not found", {"path": str(sql_path)})

    content = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"--\s*QUERY_NAME:\s*(\w+)\s*\n", flags=re.IGNORECASE)
    matches = list(pattern.finditer(content))
    queries: dict[str, str] = {}

    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        sql_body = content[start:end].strip().rstrip(";")
        if sql_body:
            queries[name] = sql_body

    return queries


class LocalWarehouseRunner:
    """Builds and queries the local DuckDB star schema."""

    def __init__(self, db_path: Path | None = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.paths.duckdb_path
        self.analytics_sql_path = settings.paths.sql_analytics_dir / "01_advanced_kpi_queries.sql"

    def _connect(self) -> duckdb.DuckDBPyConnection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            return duckdb.connect(str(self.db_path))
        except Exception as exc:
            raise WarehouseConnectionError(
                "Failed to connect to local DuckDB warehouse",
                {"db_path": str(self.db_path), "error": str(exc)},
            ) from exc

    def build_star_schema(self, processed_dir: Path | None = None) -> dict[str, int]:
        """Load cleaned Parquet tables into DuckDB star-schema fact & dim tables."""
        settings = get_settings()
        src_dir = processed_dir or settings.paths.data_processed_dir

        customers = load_dataframe(src_dir / "customers_clean.parquet")
        products = load_dataframe(src_dir / "products_clean.parquet")
        orders = load_dataframe(src_dir / "orders_clean.parquet")
        payments = load_dataframe(src_dir / "payments_clean.parquet")

        dim_customer = customers[
            [
                "customer_id",
                "email",
                "age",
                "region",
                "city",
                "acquisition_channel",
                "loyalty_tier",
                "signup_date",
            ]
        ].copy()
        dim_customer.insert(0, "customer_key", range(1, len(dim_customer) + 1))

        dim_product = products[
            [
                "product_id",
                "product_name",
                "category",
                "subcategory",
                "supplier",
                "unit_cost",
                "unit_price",
                "unit_margin",
                "unit_margin_pct",
                "stock_qty",
            ]
        ].copy()
        dim_product.insert(0, "product_key", range(1, len(dim_product) + 1))

        dim_date = build_dim_date(orders)

        unique_methods = sorted(payments["payment_method"].dropna().unique().tolist())
        dim_payment_method = pd.DataFrame(
            {
                "payment_method_key": range(1, len(unique_methods) + 1),
                "payment_method": unique_methods,
            }
        )

        fact_orders = orders.copy()
        fact_orders["date_key"] = pd.to_datetime(fact_orders["order_date"]).dt.strftime("%Y%m%d").astype(int)
        fact_orders["order_date"] = pd.to_datetime(fact_orders["order_date"]).dt.date
        fact_orders = fact_orders[
            [
                "order_id",
                "customer_id",
                "product_id",
                "date_key",
                "order_timestamp",
                "order_date",
                "quantity",
                "unit_price",
                "unit_cost",
                "discount_pct",
                "shipping_cost",
                "gross_amount",
                "discount_amount",
                "net_sales",
                "total_order_value",
                "cogs",
                "realized_revenue",
                "gross_profit",
                "order_status",
                "is_realized_sale",
                "delivery_days",
            ]
        ]

        fact_payments = payments[
            [
                "payment_id",
                "order_id",
                "payment_method",
                "payment_status",
                "payment_timestamp",
                "amount_paid",
                "processing_fee",
                "refunded_amount",
            ]
        ].copy()

        tables = {
            "DIM_CUSTOMER": dim_customer,
            "DIM_PRODUCT": dim_product,
            "DIM_DATE": dim_date,
            "DIM_PAYMENT_METHOD": dim_payment_method,
            "FACT_ORDERS": fact_orders,
            "FACT_PAYMENTS": fact_payments,
        }

        with self._connect() as conn:
            for table_name, df in tables.items():
                conn.register("_tmp_df", df)
                conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM _tmp_df")
                conn.unregister("_tmp_df")

        row_counts = {name: len(df) for name, df in tables.items()}
        logger.info("Local DuckDB star schema built at %s: %s", self.db_path, row_counts)
        return row_counts

    def run_query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        """Execute a read-only analytical SQL query and return a DataFrame."""
        try:
            with self._connect() as conn:
                return conn.execute(sql, params or []).fetchdf()
        except Exception as exc:
            raise SQLQueryExecutionError(
                "Local SQL query execution failed",
                {"error": str(exc)},
            ) from exc

    def run_named_query(self, query_name: str, sql_path: Path | None = None) -> pd.DataFrame:
        """Execute one named query from ``01_advanced_kpi_queries.sql``."""
        queries = parse_named_sql_queries(sql_path or self.analytics_sql_path)
        if query_name not in queries:
            raise SQLQueryExecutionError(
                "Requested named query not found",
                {"query_name": query_name, "available": list(queries.keys())},
            )
        return self.run_query(queries[query_name])

    def run_all_named_queries(self, sql_path: Path | None = None) -> dict[str, pd.DataFrame]:
        """Execute every named analytical query and return a dictionary of DataFrames."""
        queries = parse_named_sql_queries(sql_path or self.analytics_sql_path)
        return {name: self.run_query(sql) for name, sql in queries.items()}
