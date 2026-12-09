"""Realistic synthetic e-commerce dataset generator.

Generates four relational tables (customers, products, orders, payments) with:
- Realistic seasonality, weekend spikes, YoY growth, and category preferences.
- Behavioral churn signals driven by tenure, loyalty tier, discount sensitivity,
  and order/return friction.
- Controlled data quality anomalies (duplicates, whitespace/casing noise,
  missing non-key attributes, and edge-case numeric outliers) so the Module 4
  ETL cleaning pipeline can detect, log, and remediate them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.utils.exceptions import DataGenerationError
from src.utils.io_helpers import save_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America"]
REGION_WEIGHTS = [0.42, 0.28, 0.20, 0.10]

REGION_CITIES: dict[str, list[str]] = {
    "North America": ["New York", "Austin", "Chicago", "Seattle", "Toronto"],
    "Europe": ["London", "Berlin", "Paris", "Amsterdam", "Madrid"],
    "Asia-Pacific": ["Singapore", "Tokyo", "Sydney", "Bengaluru", "Seoul"],
    "Latin America": ["Sao Paulo", "Mexico City", "Bogota", "Santiago", "Buenos Aires"],
}

ACQUISITION_CHANNELS = ["Organic Search", "Paid Social", "Email", "Referral", "Direct"]
CHANNEL_WEIGHTS = [0.32, 0.24, 0.18, 0.14, 0.12]

LOYALTY_TIERS = ["Bronze", "Silver", "Gold", "Platinum"]
LOYALTY_WEIGHTS = [0.45, 0.30, 0.17, 0.08]

PRODUCT_CATALOG: dict[str, list[tuple[str, float, float]]] = {
    "Electronics": [
        ("Wireless Headphones", 45.0, 129.0),
        ("Smart Watch", 70.0, 219.0),
        ("USB-C Hub", 14.0, 44.0),
        ("Mechanical Keyboard", 38.0, 115.0),
        ("4K Webcam", 32.0, 95.0),
        ("Portable SSD 1TB", 48.0, 119.0),
    ],
    "Apparel": [
        ("Running Jacket", 22.0, 74.0),
        ("Merino Wool Sweater", 28.0, 89.0),
        ("Denim Jeans", 19.0, 64.0),
        ("Athletic Sneakers", 30.0, 98.0),
        ("Cotton Polo Shirt", 11.0, 39.0),
    ],
    "Home & Kitchen": [
        ("Espresso Machine", 85.0, 249.0),
        ("Air Fryer Pro", 42.0, 129.0),
        ("Cast Iron Skillet", 18.0, 54.0),
        ("Memory Foam Pillow", 16.0, 49.0),
        ("Robot Vacuum", 110.0, 319.0),
    ],
    "Beauty & Personal Care": [
        ("Vitamin C Serum", 8.0, 34.0),
        ("Hydrating Moisturizer", 9.0, 38.0),
        ("Ionic Hair Dryer", 26.0, 84.0),
        ("Sunscreen SPF 50", 6.0, 24.0),
        ("Electric Toothbrush", 20.0, 69.0),
    ],
    "Sports & Outdoors": [
        ("Yoga Mat Pro", 12.0, 42.0),
        ("Adjustable Dumbbells", 55.0, 169.0),
        ("Insulated Water Bottle", 8.0, 29.0),
        ("Camping Tent 2P", 48.0, 149.0),
        ("Cycling Helmet", 21.0, 68.0),
    ],
    "Books & Media": [
        ("Data Engineering Handbook", 14.0, 46.0),
        ("AI Systems Design", 16.0, 49.0),
        ("Noise-Free Vinyl LP", 11.0, 32.0),
        ("Productivity Planner", 6.0, 22.0),
        ("Smart E-Reader Cover", 9.0, 28.0),
    ],
}

SUPPLIERS = ["ApexSupply", "GlobalGoods", "PrimeSource", "NovaTrade", "VertexLogistics"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "PayPal", "Apple Pay", "Bank Transfer", "BNPL"]
PAYMENT_WEIGHTS = [0.42, 0.20, 0.18, 0.10, 0.05, 0.05]


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters controlling dataset scale and date boundaries."""

    num_customers: int = 2500
    num_products: int = 180
    num_orders: int = 18000
    start_date: str = "2024-06-01"
    end_date: str = "2026-11-30"
    random_seed: int = 42
    inject_anomalies: bool = True


def generate_customers(
    rng: np.random.Generator,
    num_customers: int,
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Create synthetic customer profiles with latent churn risk propensity."""
    if num_customers <= 0:
        raise DataGenerationError("num_customers must be positive", {"num_customers": num_customers})

    regions = rng.choice(REGIONS, size=num_customers, p=REGION_WEIGHTS)
    channels = rng.choice(ACQUISITION_CHANNELS, size=num_customers, p=CHANNEL_WEIGHTS)
    tiers = rng.choice(LOYALTY_TIERS, size=num_customers, p=LOYALTY_WEIGHTS)
    ages = rng.integers(18, 72, size=num_customers)

    # Customers sign up across a window starting 180 days before order history begins
    signup_origin = start_dt - timedelta(days=180)
    max_signup_span = max((end_dt - timedelta(days=60) - signup_origin).days, 30)
    signup_offsets = rng.integers(0, max_signup_span, size=num_customers)
    signup_dates = [signup_origin + timedelta(days=int(d)) for d in signup_offsets]

    cities = [rng.choice(REGION_CITIES[r]) for r in regions]
    customer_ids = [f"CUST-{i:05d}" for i in range(1, num_customers + 1)]
    emails = [f"user{i}@shopmail.example.com" for i in range(1, num_customers + 1)]

    # Latent churn propensity used during order placement so churn is learnable
    tier_churn_penalty = {"Bronze": 0.34, "Silver": 0.22, "Gold": 0.12, "Platinum": 0.06}
    channel_penalty = {
        "Paid Social": 0.08,
        "Email": -0.02,
        "Organic Search": 0.0,
        "Referral": -0.04,
        "Direct": 0.01,
    }
    base_propensity = np.array(
        [
            np.clip(
                tier_churn_penalty[t] + channel_penalty[c] + rng.normal(0.0, 0.08),
                0.03,
                0.75,
            )
            for t, c in zip(tiers, channels)
        ]
    )

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "email": emails,
            "age": ages,
            "region": regions,
            "city": cities,
            "acquisition_channel": channels,
            "loyalty_tier": tiers,
            "signup_date": pd.to_datetime(signup_dates),
            "_churn_propensity": np.round(base_propensity, 4),
        }
    )


def generate_products(rng: np.random.Generator, num_products: int) -> pd.DataFrame:
    """Create synthetic product catalog spanning 6 e-commerce categories."""
    if num_products <= 0:
        raise DataGenerationError("num_products must be positive", {"num_products": num_products})

    categories = list(PRODUCT_CATALOG.keys())
    rows: list[dict[str, Any]] = []
    for idx in range(1, num_products + 1):
        category = categories[(idx - 1) % len(categories)]
        templates = PRODUCT_CATALOG[category]
        subcat, base_cost, base_price = templates[idx % len(templates)]
        price_multiplier = float(rng.uniform(0.88, 1.18))
        unit_cost = round(base_cost * price_multiplier, 2)
        unit_price = round(max(base_price * price_multiplier, unit_cost * 1.25), 2)
        rows.append(
            {
                "product_id": f"PROD-{idx:04d}",
                "product_name": f"{subcat} v{(idx % 5) + 1}",
                "category": category,
                "subcategory": subcat,
                "supplier": str(rng.choice(SUPPLIERS)),
                "unit_cost": unit_cost,
                "unit_price": unit_price,
                "stock_qty": int(rng.integers(15, 650)),
            }
        )
    return pd.DataFrame(rows)


def _build_daily_order_weights(dates: pd.DatetimeIndex) -> np.ndarray:
    """Compute realistic temporal weights with YoY growth, Q4 surge, and weekend lift."""
    day_index = np.arange(len(dates), dtype=float)
    trend = 1.0 + 0.35 * (day_index / max(len(dates) - 1, 1))
    # Annual seasonality peaking in November/December
    day_of_year = dates.day_of_year.to_numpy()
    annual_wave = 1.0 + 0.22 * np.sin(2.0 * np.pi * (day_of_year - 240) / 365.25)
    holiday_boost = np.where(dates.month.isin([11, 12]), 1.38, 1.0)
    summer_boost = np.where(dates.month.isin([6, 7]), 1.10, 1.0)
    weekend_boost = np.where(dates.day_of_week >= 4, 1.18, 1.0)

    weights = trend * annual_wave * holiday_boost * summer_boost * weekend_boost
    return weights / weights.sum()


def generate_orders_and_payments(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    num_orders: int,
    start_dt: datetime,
    end_dt: datetime,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic orders and corresponding payment transactions."""
    if num_orders <= 0:
        raise DataGenerationError("num_orders must be positive", {"num_orders": num_orders})

    all_days = pd.date_range(start=start_dt, end=end_dt, freq="D")
    daily_probs = _build_daily_order_weights(all_days)
    sampled_days = rng.choice(all_days, size=num_orders, p=daily_probs)

    # Split customers into active vs. churned-before-last-90-days based on propensity
    cutoff_90d = end_dt - timedelta(days=90)
    churn_flags = rng.random(len(customers_df)) < customers_df["_churn_propensity"].to_numpy()

    tier_activity_weight = customers_df["loyalty_tier"].map(
        {"Bronze": 0.7, "Silver": 1.1, "Gold": 1.6, "Platinum": 2.3}
    ).to_numpy()
    active_probs = tier_activity_weight / tier_activity_weight.sum()
    non_churned_mask = ~churn_flags
    retained_weights = np.where(non_churned_mask, tier_activity_weight, 0.0)
    if retained_weights.sum() == 0:
        retained_weights = tier_activity_weight
    retained_probs = retained_weights / retained_weights.sum()

    cust_ids = customers_df["customer_id"].to_numpy()
    cust_signups = pd.to_datetime(customers_df["signup_date"]).to_numpy()
    cust_tiers = customers_df["loyalty_tier"].to_numpy()
    cust_churn_map = dict(zip(cust_ids, churn_flags))

    prod_ids = products_df["product_id"].to_numpy()
    prod_prices = products_df["unit_price"].to_numpy()
    prod_costs = products_df["unit_cost"].to_numpy()

    # Sample customer per order ensuring churned customers do not order after cutoff_90d
    chosen_cust_idx = np.empty(num_orders, dtype=int)
    for i, day in enumerate(sampled_days):
        ts = pd.Timestamp(day)
        if ts > pd.Timestamp(cutoff_90d):
            idx = int(rng.choice(len(customers_df), p=retained_probs))
        else:
            idx = int(rng.choice(len(customers_df), p=active_probs))
        # Ensure order date is not earlier than customer signup date
        if ts < pd.Timestamp(cust_signups[idx]):
            sampled_days[i] = pd.Timestamp(cust_signups[idx]) + timedelta(
                days=int(rng.integers(0, 15))
            )
            if pd.Timestamp(sampled_days[i]) > pd.Timestamp(end_dt):
                sampled_days[i] = pd.Timestamp(end_dt)
        chosen_cust_idx[i] = idx

    chosen_prod_idx = rng.choice(len(products_df), size=num_orders)
    quantities = rng.choice([1, 2, 3, 4, 5], size=num_orders, p=[0.54, 0.25, 0.12, 0.06, 0.03])

    order_rows: list[dict[str, Any]] = []
    payment_rows: list[dict[str, Any]] = []

    for i in range(num_orders):
        c_idx = chosen_cust_idx[i]
        p_idx = int(chosen_prod_idx[i])
        cid = str(cust_ids[c_idx])
        tier = str(cust_tiers[c_idx])
        is_churn_cohort = bool(cust_churn_map[cid])

        order_ts = pd.Timestamp(sampled_days[i]) + timedelta(
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        qty = int(quantities[i])
        unit_price = float(prod_prices[p_idx])
        unit_cost = float(prod_costs[p_idx])

        # Loyalty and seasonal discount logic
        base_disc = 0.05 if order_ts.month in (11, 12) else 0.0
        tier_disc = {"Bronze": 0.0, "Silver": 0.03, "Gold": 0.06, "Platinum": 0.10}[tier]
        promo_disc = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.55, 0.20, 0.15, 0.10]))
        discount_pct = round(min(base_disc + tier_disc + promo_disc, 0.35), 2)

        shipping_cost = 0.0 if (unit_price * qty >= 100.0 or tier == "Platinum") else round(
            float(rng.uniform(4.99, 14.99)), 2
        )

        # Churned cohort experiences slightly higher return/cancellation friction
        if is_churn_cohort:
            status_probs = [0.68, 0.08, 0.03, 0.10, 0.11]
        else:
            status_probs = [0.80, 0.08, 0.04, 0.04, 0.04]
        order_status = str(
            rng.choice(
                ["Completed", "Shipped", "Processing", "Cancelled", "Returned"],
                p=status_probs,
            )
        )
        delivery_days = (
            int(rng.integers(2, 9))
            if not is_churn_cohort
            else int(rng.integers(3, 14))
        )

        order_id = f"ORD-{i + 1:06d}"
        net_amount = round(unit_price * qty * (1.0 - discount_pct) + shipping_cost, 2)

        order_rows.append(
            {
                "order_id": order_id,
                "customer_id": cid,
                "product_id": str(prod_ids[p_idx]),
                "order_timestamp": order_ts,
                "quantity": qty,
                "unit_price": unit_price,
                "unit_cost": unit_cost,
                "discount_pct": discount_pct,
                "shipping_cost": shipping_cost,
                "order_status": order_status,
                "delivery_days": delivery_days,
            }
        )

        pay_method = str(rng.choice(PAYMENT_METHODS, p=PAYMENT_WEIGHTS))
        if order_status == "Cancelled":
            pay_status = str(rng.choice(["Failed", "Refunded"], p=[0.65, 0.35]))
            refunded_amount = net_amount if pay_status == "Refunded" else 0.0
        elif order_status == "Returned":
            pay_status = "Refunded"
            refunded_amount = net_amount
        elif order_status == "Processing":
            pay_status = str(rng.choice(["Captured", "Pending"], p=[0.75, 0.25]))
            refunded_amount = 0.0
        else:
            pay_status = "Captured"
            refunded_amount = 0.0

        fee_rate = {
            "Credit Card": 0.029,
            "Debit Card": 0.015,
            "PayPal": 0.032,
            "Apple Pay": 0.025,
            "Bank Transfer": 0.008,
            "BNPL": 0.040,
        }[pay_method]
        processing_fee = round(net_amount * fee_rate, 2) if pay_status != "Failed" else 0.0

        payment_rows.append(
            {
                "payment_id": f"PAY-{i + 1:06d}",
                "order_id": order_id,
                "payment_timestamp": order_ts + timedelta(minutes=int(rng.integers(1, 20))),
                "payment_method": pay_method,
                "payment_status": pay_status,
                "amount_paid": net_amount if pay_status != "Failed" else 0.0,
                "processing_fee": processing_fee,
                "refunded_amount": refunded_amount,
            }
        )

    orders_df = pd.DataFrame(order_rows).sort_values("order_timestamp").reset_index(drop=True)
    payments_df = pd.DataFrame(payment_rows).sort_values("payment_timestamp").reset_index(drop=True)
    return orders_df, payments_df


def inject_data_anomalies(
    rng: np.random.Generator,
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    payments_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Inject controlled duplicates, casing noise, nulls, and numeric outliers for ETL."""
    cust = customers_df.copy()
    prod = products_df.copy()
    ord_df = orders_df.copy()
    pay = payments_df.copy()

    # 1. Duplicate rows (approx 0.5% in customers and orders)
    dup_cust = cust.sample(n=max(5, len(cust) // 200), random_state=42)
    cust = pd.concat([cust, dup_cust], ignore_index=True)

    dup_ord = ord_df.sample(n=max(10, len(ord_df) // 200), random_state=42)
    ord_df = pd.concat([ord_df, dup_ord], ignore_index=True)

    # 2. Casing and whitespace inconsistencies
    noisy_cust_idx = rng.choice(len(cust), size=max(10, len(cust) // 50), replace=False)
    cust.loc[noisy_cust_idx, "region"] = cust.loc[noisy_cust_idx, "region"].apply(
        lambda s: f"  {str(s).lower()} "
    )
    noisy_prod_idx = rng.choice(len(prod), size=max(5, len(prod) // 20), replace=False)
    prod.loc[noisy_prod_idx, "category"] = prod.loc[noisy_prod_idx, "category"].apply(
        lambda s: f" {str(s).upper()} "
    )

    # 3. Missing non-critical values
    null_city_idx = rng.choice(len(cust), size=max(10, len(cust) // 100), replace=False)
    cust.loc[null_city_idx, "city"] = np.nan

    null_disc_idx = rng.choice(len(ord_df), size=max(20, len(ord_df) // 150), replace=False)
    ord_df.loc[null_disc_idx, "discount_pct"] = np.nan

    null_pm_idx = rng.choice(len(pay), size=max(15, len(pay) // 200), replace=False)
    pay.loc[null_pm_idx, "payment_method"] = np.nan

    # 4. Invalid edge-case numeric anomalies
    bad_qty_idx = rng.choice(len(ord_df), size=max(5, len(ord_df) // 500), replace=False)
    ord_df.loc[bad_qty_idx, "quantity"] = -1

    bad_disc_idx = rng.choice(len(ord_df), size=max(5, len(ord_df) // 500), replace=False)
    ord_df.loc[bad_disc_idx, "discount_pct"] = 1.45

    return cust, prod, ord_df, pay


def generate_all_datasets(
    config: GeneratorConfig | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate and persist raw synthetic e-commerce CSV tables.

    Returns:
        Mapping from dataset name to written CSV file path.
    """
    settings = get_settings()
    cfg = config or GeneratorConfig(random_seed=settings.random_seed)
    target_dir = output_dir or settings.paths.data_raw_dir

    start_dt = datetime.fromisoformat(cfg.start_date)
    end_dt = datetime.fromisoformat(cfg.end_date)
    if end_dt <= start_dt:
        raise DataGenerationError(
            "end_date must be after start_date",
            {"start_date": cfg.start_date, "end_date": cfg.end_date},
        )

    rng = np.random.default_rng(cfg.random_seed)
    logger.info(
        "Generating synthetic e-commerce data: customers=%d, products=%d, orders=%d",
        cfg.num_customers,
        cfg.num_products,
        cfg.num_orders,
    )

    customers_df = generate_customers(rng, cfg.num_customers, start_dt, end_dt)
    products_df = generate_products(rng, cfg.num_products)
    orders_df, payments_df = generate_orders_and_payments(
        rng=rng,
        customers_df=customers_df,
        products_df=products_df,
        num_orders=cfg.num_orders,
        start_dt=start_dt,
        end_dt=end_dt,
    )

    # Drop internal propensity helper before persisting raw table
    customers_df = customers_df.drop(columns=["_churn_propensity"])

    if cfg.inject_anomalies:
        customers_df, products_df, orders_df, payments_df = inject_data_anomalies(
            rng, customers_df, products_df, orders_df, payments_df
        )

    outputs = {
        "customers": save_dataframe(customers_df, target_dir / "customers.csv"),
        "products": save_dataframe(products_df, target_dir / "products.csv"),
        "orders": save_dataframe(orders_df, target_dir / "orders.csv"),
        "payments": save_dataframe(payments_df, target_dir / "payments.csv"),
    }
    logger.info("Raw synthetic datasets saved to %s", target_dir)
    return outputs
