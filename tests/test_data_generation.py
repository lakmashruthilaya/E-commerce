"""Tests for synthetic e-commerce dataset generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_generation.generator import GeneratorConfig, generate_all_datasets


def test_generate_all_datasets_creates_expected_tables(tmp_path: Path) -> None:
    """Generator should write all 4 tables with expected schemas and controlled anomalies."""
    cfg = GeneratorConfig(
        num_customers=120,
        num_products=30,
        num_orders=600,
        random_seed=7,
        inject_anomalies=True,
    )
    paths = generate_all_datasets(config=cfg, output_dir=tmp_path)

    assert set(paths.keys()) == {"customers", "products", "orders", "payments"}
    for file_path in paths.values():
        assert file_path.exists()

    customers = pd.read_csv(paths["customers"])
    products = pd.read_csv(paths["products"])
    orders = pd.read_csv(paths["orders"])
    payments = pd.read_csv(paths["payments"])

    assert len(customers) >= 120
    assert len(products) == 30
    assert len(orders) >= 600
    assert len(payments) == 600

    assert {"customer_id", "region", "loyalty_tier", "signup_date"}.issubset(customers.columns)
    assert {"product_id", "category", "unit_cost", "unit_price"}.issubset(products.columns)
    assert {"order_id", "customer_id", "product_id", "order_timestamp", "quantity"}.issubset(
        orders.columns
    )
    assert {"payment_id", "order_id", "payment_method", "payment_status", "amount_paid"}.issubset(
        payments.columns
    )

    # Confirm controlled anomalies were injected for ETL testing
    assert orders["customer_id"].isin(customers["customer_id"]).all()
    assert orders["product_id"].isin(products["product_id"]).all()
    assert (orders["quantity"] < 0).any()
    assert orders["discount_pct"].isna().any()
