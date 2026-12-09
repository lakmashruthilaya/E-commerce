"""Data cleaning, standardization, and referential integrity validation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.utils.exceptions import DataValidationError
from src.utils.io_helpers import load_dataframe, save_dataframe, save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

CANONICAL_CATEGORY_MAP = {
    "electronics": "Electronics",
    "apparel": "Apparel",
    "home & kitchen": "Home & Kitchen",
    "beauty & personal care": "Beauty & Personal Care",
    "sports & outdoors": "Sports & Outdoors",
    "books & media": "Books & Media",
}

CANONICAL_REGION_MAP = {
    "north america": "North America",
    "europe": "Europe",
    "asia-pacific": "Asia-Pacific",
    "latin america": "Latin America",
}


def _normalize_series(series: pd.Series, mapping: dict[str, str] | None = None) -> pd.Series:
    """Strip whitespace, normalize case, and optionally map to canonical labels."""
    cleaned = series.astype("string").str.strip()
    if mapping is not None:
        lowered = cleaned.str.lower()
        mapped = lowered.map(mapping)
        return mapped.fillna(cleaned.str.title())
    return cleaned.str.title()


def clean_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, standardize, and validate the customers table."""
    initial_rows = len(df)
    out = df.copy()

    out = out.dropna(subset=["customer_id"])
    out = out.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)
    duplicates_removed = initial_rows - len(out)

    out["region"] = _normalize_series(out["region"], CANONICAL_REGION_MAP).astype(str)
    missing_cities = int(out["city"].isna().sum())
    out["city"] = out["city"].fillna("Unknown").astype(str).str.strip().str.title()
    out["acquisition_channel"] = out["acquisition_channel"].fillna("Direct").astype(str).str.strip()
    out["loyalty_tier"] = out["loyalty_tier"].fillna("Bronze").astype(str).str.strip()
    out["signup_date"] = pd.to_datetime(out["signup_date"], errors="coerce")
    out["age"] = pd.to_numeric(out["age"], errors="coerce").fillna(35).clip(18, 100).astype(int)

    if out["signup_date"].isna().any():
        raise DataValidationError(
            "Customers table contains unparseable signup_date values",
            {"null_count": int(out["signup_date"].isna().sum())},
        )

    stats = {
        "initial_rows": initial_rows,
        "final_rows": len(out),
        "duplicates_removed": duplicates_removed,
        "missing_cities_imputed": missing_cities,
    }
    return out, stats


def clean_products(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, normalize categories, and compute catalog unit margin."""
    initial_rows = len(df)
    out = df.copy()
    out = out.dropna(subset=["product_id"]).drop_duplicates(subset=["product_id"], keep="first")
    out["category"] = _normalize_series(out["category"], CANONICAL_CATEGORY_MAP).astype(str)
    out["subcategory"] = out["subcategory"].astype(str).str.strip()
    out["supplier"] = out["supplier"].astype(str).str.strip()
    out["unit_cost"] = pd.to_numeric(out["unit_cost"], errors="coerce").clip(lower=0.01)
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce").clip(lower=0.01)
    out["unit_margin"] = (out["unit_price"] - out["unit_cost"]).round(2)
    out["unit_margin_pct"] = np.where(
        out["unit_price"] > 0,
        (out["unit_margin"] / out["unit_price"]).round(4),
        0.0,
    )
    out = out.reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "final_rows": len(out),
        "duplicates_removed": initial_rows - len(out),
    }
    return out, stats


def clean_orders(
    df: pd.DataFrame,
    valid_customer_ids: set[str],
    valid_product_ids: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate orders, resolve anomalies, validate FKs, and compute revenue metrics."""
    initial_rows = len(df)
    out = df.copy()

    out = out.dropna(subset=["order_id", "customer_id", "product_id"])
    out = out.drop_duplicates(subset=["order_id"], keep="first")
    duplicates_removed = initial_rows - len(out)

    out["order_timestamp"] = pd.to_datetime(out["order_timestamp"], errors="coerce")
    out = out.dropna(subset=["order_timestamp"])

    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    invalid_qty_mask = out["quantity"].isna() | (out["quantity"] <= 0)
    invalid_qty_removed = int(invalid_qty_mask.sum())
    out = out.loc[~invalid_qty_mask].copy()
    out["quantity"] = out["quantity"].astype(int)

    missing_discounts = int(out["discount_pct"].isna().sum())
    out["discount_pct"] = pd.to_numeric(out["discount_pct"], errors="coerce").fillna(0.0)
    out_of_range_discounts = int(((out["discount_pct"] < 0.0) | (out["discount_pct"] > 0.60)).sum())
    out["discount_pct"] = out["discount_pct"].clip(0.0, 0.60).round(4)

    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce").clip(lower=0.01)
    out["unit_cost"] = pd.to_numeric(out["unit_cost"], errors="coerce").clip(lower=0.01)
    out["shipping_cost"] = pd.to_numeric(out["shipping_cost"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["delivery_days"] = pd.to_numeric(out["delivery_days"], errors="coerce").fillna(5).clip(1, 30).astype(int)
    out["order_status"] = out["order_status"].astype(str).str.strip().str.title()

    fk_valid_mask = out["customer_id"].isin(valid_customer_ids) & out["product_id"].isin(
        valid_product_ids
    )
    orphan_rows_removed = int((~fk_valid_mask).sum())
    out = out.loc[fk_valid_mask].copy()

    # Financial derivations
    out["gross_amount"] = (out["unit_price"] * out["quantity"]).round(2)
    out["discount_amount"] = (out["gross_amount"] * out["discount_pct"]).round(2)
    out["net_sales"] = (out["gross_amount"] - out["discount_amount"]).round(2)
    out["total_order_value"] = (out["net_sales"] + out["shipping_cost"]).round(2)
    out["cogs"] = (out["unit_cost"] * out["quantity"]).round(2)
    out["is_realized_sale"] = ~out["order_status"].isin(["Cancelled", "Returned"])
    out["realized_revenue"] = np.where(out["is_realized_sale"], out["net_sales"], 0.0).round(2)
    out["gross_profit"] = np.where(
        out["is_realized_sale"], out["net_sales"] - out["cogs"], 0.0
    ).round(2)
    out["order_date"] = out["order_timestamp"].dt.normalize()
    out = out.sort_values("order_timestamp").reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "final_rows": len(out),
        "duplicates_removed": duplicates_removed,
        "invalid_qty_removed": invalid_qty_removed,
        "missing_discounts_imputed": missing_discounts,
        "out_of_range_discounts_clamped": out_of_range_discounts,
        "orphan_rows_removed": orphan_rows_removed,
    }
    return out, stats


def clean_payments(
    df: pd.DataFrame,
    valid_order_ids: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate payments, impute payment methods, and enforce order foreign keys."""
    initial_rows = len(df)
    out = df.copy()

    out = out.dropna(subset=["payment_id", "order_id"])
    out = out.drop_duplicates(subset=["payment_id"], keep="first")
    duplicates_removed = initial_rows - len(out)

    missing_methods = int(out["payment_method"].isna().sum())
    out["payment_method"] = out["payment_method"].fillna("Unknown").astype(str).str.strip()
    out["payment_status"] = out["payment_status"].fillna("Captured").astype(str).str.strip().str.title()
    out["payment_timestamp"] = pd.to_datetime(out["payment_timestamp"], errors="coerce")

    fk_valid_mask = out["order_id"].isin(valid_order_ids)
    orphan_rows_removed = int((~fk_valid_mask).sum())
    out = out.loc[fk_valid_mask].copy()

    out["amount_paid"] = pd.to_numeric(out["amount_paid"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["processing_fee"] = (
        pd.to_numeric(out["processing_fee"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["refunded_amount"] = (
        pd.to_numeric(out["refunded_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out = out.sort_values("payment_timestamp").reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "final_rows": len(out),
        "duplicates_removed": duplicates_removed,
        "missing_methods_imputed": missing_methods,
        "orphan_rows_removed": orphan_rows_removed,
    }
    return out, stats


def run_cleaning_pipeline(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end cleaning across all 4 tables and persist cleaned Parquet files."""
    settings = get_settings()
    src_dir = raw_dir or settings.paths.data_raw_dir
    dst_dir = processed_dir or settings.paths.data_processed_dir
    rpt_path = report_path or (settings.paths.models_reports_dir / "cleaning_report.json")

    logger.info("Starting ETL cleaning pipeline from %s", src_dir)
    raw_customers = load_dataframe(src_dir / "customers.csv")
    raw_products = load_dataframe(src_dir / "products.csv")
    raw_orders = load_dataframe(src_dir / "orders.csv")
    raw_payments = load_dataframe(src_dir / "payments.csv")

    customers_clean, cust_stats = clean_customers(raw_customers)
    products_clean, prod_stats = clean_products(raw_products)

    valid_cust_ids = set(customers_clean["customer_id"])
    valid_prod_ids = set(products_clean["product_id"])
    orders_clean, ord_stats = clean_orders(raw_orders, valid_cust_ids, valid_prod_ids)

    valid_order_ids = set(orders_clean["order_id"])
    payments_clean, pay_stats = clean_payments(raw_payments, valid_order_ids)

    save_dataframe(customers_clean, dst_dir / "customers_clean.parquet")
    save_dataframe(products_clean, dst_dir / "products_clean.parquet")
    save_dataframe(orders_clean, dst_dir / "orders_clean.parquet")
    save_dataframe(payments_clean, dst_dir / "payments_clean.parquet")

    report = {
        "customers": cust_stats,
        "products": prod_stats,
        "orders": ord_stats,
        "payments": pay_stats,
    }
    save_json(report, rpt_path)
    logger.info("ETL cleaning complete. Report written to %s", rpt_path)
    return report
