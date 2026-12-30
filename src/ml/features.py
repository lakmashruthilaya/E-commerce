"""Feature engineering pipelines for sales forecasting, churn prediction, and RFM."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_daily_sales_series(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate realized daily revenue and calendar/lag features for forecasting."""
    realized = orders_df.loc[orders_df["is_realized_sale"]].copy()
    realized["order_date"] = pd.to_datetime(realized["order_date"]).dt.normalize()

    daily = (
        realized.groupby("order_date", as_index=False)
        .agg(
            daily_revenue=("realized_revenue", "sum"),
            daily_orders=("order_id", "count"),
        )
        .sort_values("order_date")
    )

    full_dates = pd.date_range(daily["order_date"].min(), daily["order_date"].max(), freq="D")
    daily = (
        pd.DataFrame({"order_date": full_dates})
        .merge(daily, on="order_date", how="left")
        .fillna({"daily_revenue": 0.0, "daily_orders": 0})
    )
    return add_time_series_features(daily)


def add_time_series_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, lag, and rolling-window predictors to a daily revenue DataFrame."""
    df = daily_df.sort_values("order_date").reset_index(drop=True).copy()
    dt = pd.to_datetime(df["order_date"])

    df["day_of_week"] = dt.dt.day_of_week
    df["day_of_month"] = dt.dt.day
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.day_of_year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_q4_holiday"] = df["month"].isin([11, 12]).astype(int)
    df["sin_dow"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["cos_dow"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["sin_annual"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["cos_annual"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["time_idx"] = np.arange(len(df), dtype=float)

    df["lag_1"] = df["daily_revenue"].shift(1)
    df["lag_7"] = df["daily_revenue"].shift(7)
    df["lag_14"] = df["daily_revenue"].shift(14)
    df["lag_28"] = df["daily_revenue"].shift(28)
    df["rolling_mean_7"] = df["daily_revenue"].shift(1).rolling(7, min_periods=1).mean()
    df["rolling_mean_14"] = df["daily_revenue"].shift(1).rolling(14, min_periods=1).mean()
    df["rolling_mean_30"] = df["daily_revenue"].shift(1).rolling(30, min_periods=1).mean()
    df["rolling_std_7"] = df["daily_revenue"].shift(1).rolling(7, min_periods=1).std().fillna(0.0)
    return df


def _aggregate_customer_window(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
    reference_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute customer behavioral features strictly up to ``reference_date``."""
    obs_orders = orders_df.loc[pd.to_datetime(orders_df["order_date"]) <= reference_date].merge(
        products_df[["product_id", "category"]], on="product_id", how="left"
    )

    agg = obs_orders.groupby("customer_id", as_index=False).agg(
        last_order_date=("order_date", "max"),
        frequency=("order_id", "count"),
        realized_orders=("is_realized_sale", "sum"),
        monetary=("realized_revenue", "sum"),
        avg_order_value=("realized_revenue", "mean"),
        avg_discount_pct=("discount_pct", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        category_diversity=("category", "nunique"),
        total_items=("quantity", "sum"),
    )
    agg["return_cancel_rate"] = np.where(
        agg["frequency"] > 0,
        (agg["frequency"] - agg["realized_orders"]) / agg["frequency"],
        0.0,
    )
    agg["recency_days"] = (
        reference_date - pd.to_datetime(agg["last_order_date"])
    ).dt.days.clip(lower=0)

    merged = customers_df.merge(agg, on="customer_id", how="inner")
    merged["tenure_days"] = (
        reference_date - pd.to_datetime(merged["signup_date"])
    ).dt.days.clip(lower=1)
    merged["order_rate_per_month"] = (merged["frequency"] / (merged["tenure_days"] / 30.0)).round(4)

    return merged[
        [
            "customer_id",
            "age",
            "region",
            "acquisition_channel",
            "loyalty_tier",
            "tenure_days",
            "recency_days",
            "frequency",
            "monetary",
            "avg_order_value",
            "avg_discount_pct",
            "avg_delivery_days",
            "return_cancel_rate",
            "category_diversity",
            "total_items",
            "order_rate_per_month",
        ]
    ].copy()


def build_churn_training_dataset(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
    inactivity_days: int = 90,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Construct zero-leakage churn dataset using observation + future label windows.

    Features are calculated up to ``cutoff_date = max_date - inactivity_days``.
    A customer is labeled ``is_churned = 1`` if they made zero orders in
    ``(cutoff_date, max_date]``; otherwise ``0``.
    """
    max_date = pd.to_datetime(orders_df["order_date"]).max().normalize()
    cutoff_date = max_date - pd.Timedelta(days=inactivity_days)

    features = _aggregate_customer_window(customers_df, orders_df, products_df, cutoff_date)
    future_orders = orders_df.loc[pd.to_datetime(orders_df["order_date"]) > cutoff_date]
    active_in_future = set(future_orders["customer_id"].unique())

    features["is_churned"] = (~features["customer_id"].isin(active_in_future)).astype(int)
    return features, cutoff_date


def build_current_churn_scoring_features(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute customer behavioral features using all available order history."""
    max_date = pd.to_datetime(orders_df["order_date"]).max().normalize()
    return _aggregate_customer_window(customers_df, orders_df, products_df, max_date)


def build_rfm_features(customers_df: pd.DataFrame, orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary (RFM) table for active customers."""
    realized = orders_df.loc[orders_df["is_realized_sale"]].copy()
    max_date = pd.to_datetime(orders_df["order_date"]).max().normalize()

    rfm = realized.groupby("customer_id", as_index=False).agg(
        last_order_date=("order_date", "max"),
        frequency=("order_id", "count"),
        monetary=("realized_revenue", "sum"),
        avg_order_value=("realized_revenue", "mean"),
    )
    rfm["recency_days"] = (max_date - pd.to_datetime(rfm["last_order_date"])).dt.days.clip(lower=0)

    out = customers_df[["customer_id", "region", "loyalty_tier", "acquisition_channel"]].merge(
        rfm, on="customer_id", how="inner"
    )
    return out.drop(columns=["last_order_date"]).reset_index(drop=True)
