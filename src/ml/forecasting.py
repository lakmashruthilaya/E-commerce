"""Daily sales forecasting models, chronological evaluation, and 30-day forward projection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config.settings import get_settings
from src.ml.features import add_time_series_features, build_daily_sales_series
from src.utils.exceptions import ModelTrainingError
from src.utils.io_helpers import load_dataframe, save_dataframe
from src.utils.logger import get_logger

matplotlib.use("Agg")
logger = get_logger(__name__)

FORECAST_FEATURE_COLS = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "is_q4_holiday",
    "sin_dow",
    "cos_dow",
    "sin_annual",
    "cos_annual",
    "time_idx",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
    "rolling_std_7",
]


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R² from ground-truth and predicted arrays."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    non_zero = y_true > 1e-6
    mape = (
        float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
        if non_zero.any()
        else 0.0
    )
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def _forecast_future_days(
    model: Any,
    history_df: pd.DataFrame,
    horizon_days: int,
    residual_std: float,
) -> pd.DataFrame:
    """Recursively predict daily revenue with empirical 95% confidence bounds."""
    working = history_df[["order_date", "daily_revenue"]].copy()
    working["order_date"] = pd.to_datetime(working["order_date"]).dt.normalize()
    last_date = working["order_date"].max()
    predictions: list[dict[str, Any]] = []

    for step in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=step)
        working = pd.concat(
            [working, pd.DataFrame({"order_date": [next_date], "daily_revenue": [np.nan]})],
            ignore_index=True,
        )
        feat_df = add_time_series_features(working)
        X_next = feat_df.iloc[[-1]][FORECAST_FEATURE_COLS].fillna(0.0)
        pred_val = max(0.0, float(model.predict(X_next)[0]))
        working.loc[working.index[-1], "daily_revenue"] = pred_val

        # Widen prediction uncertainty smoothly across the multi-step horizon
        horizon_scale = np.sqrt(1.0 + (step - 1) / 14.0)
        half_width_95 = 1.96 * residual_std * horizon_scale
        predictions.append(
            {
                "forecast_date": str(next_date.date()),
                "predicted_revenue": round(pred_val, 2),
                "lower_95": round(max(0.0, pred_val - half_width_95), 2),
                "upper_95": round(pred_val + half_width_95, 2),
            }
        )

    return pd.DataFrame(predictions)


def train_and_evaluate_forecasting(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
    horizon_days: int | None = None,
    test_days: int = 60,
) -> dict[str, Any]:
    """Train, benchmark, and persist the daily revenue forecasting pipeline."""
    settings = get_settings()
    src_dir = processed_dir or settings.paths.data_processed_dir
    art_dir = artifacts_dir or settings.paths.models_artifacts_dir
    rpt_dir = reports_dir or settings.paths.models_reports_dir
    horizon = horizon_days or settings.ml.forecast_horizon_days

    orders_df = load_dataframe(src_dir / "orders_clean.parquet")
    daily_df = build_daily_sales_series(orders_df)
    model_df = daily_df.dropna(subset=["lag_28"]).reset_index(drop=True)

    if len(model_df) <= test_days + 30:
        test_days = max(14, len(model_df) // 5)
    if len(model_df) < 40:
        raise ModelTrainingError("Insufficient daily history for forecasting", {"rows": len(model_df)})

    split_idx = len(model_df) - test_days
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:]

    X_train, y_train = train_df[FORECAST_FEATURE_COLS], train_df["daily_revenue"].to_numpy()
    X_test, y_test = test_df[FORECAST_FEATURE_COLS], test_df["daily_revenue"].to_numpy()

    candidates: dict[str, Any] = {
        "RidgeRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))]
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            random_state=settings.ml.random_seed,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=220, max_depth=8, random_state=settings.ml.random_seed, n_jobs=1
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            random_state=settings.ml.random_seed,
            n_jobs=1,
        ),
    }

    naive_pred = test_df["lag_7"].to_numpy()
    results: dict[str, dict[str, float]] = {
        "SeasonalNaive7d": _regression_metrics(y_test, naive_pred)
    }
    test_predictions: dict[str, np.ndarray] = {"SeasonalNaive7d": naive_pred}

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        preds = np.clip(estimator.predict(X_test), 0.0, None)
        results[name] = _regression_metrics(y_test, preds)
        test_predictions[name] = preds

    best_name = min(candidates.keys(), key=lambda k: results[k]["rmse"])
    best_estimator = candidates[best_name]
    best_test_preds = test_predictions[best_name]
    residual_std = float(np.std(y_test - best_test_preds, ddof=1)) if len(y_test) > 1 else 0.0

    # Save Actual vs Predicted test backtest rows
    backtest_df = pd.DataFrame(
        {
            "order_date": pd.to_datetime(test_df["order_date"]).dt.strftime("%Y-%m-%d"),
            "actual_revenue": np.round(y_test, 2),
            "predicted_revenue": np.round(best_test_preds, 2),
            "error": np.round(y_test - best_test_preds, 2),
        }
    )
    backtest_csv_path = save_dataframe(backtest_df, rpt_dir / "forecast_backtest.csv")

    # Refit best model on all historical rows before forward projection
    best_estimator.fit(model_df[FORECAST_FEATURE_COLS], model_df["daily_revenue"].to_numpy())

    art_dir.mkdir(parents=True, exist_ok=True)
    model_path = art_dir / "sales_forecast_model.joblib"
    joblib.dump(
        {
            "model": best_estimator,
            "model_name": best_name,
            "features": FORECAST_FEATURE_COLS,
            "residual_std": residual_std,
        },
        model_path,
    )

    forecast_df = _forecast_future_days(best_estimator, daily_df, horizon, residual_std)
    forecast_csv_path = save_dataframe(forecast_df, rpt_dir / "forecast_30d.csv")

    # Diagnostic plot with confidence interval band
    ml_plot_dir = rpt_dir / "ml"
    ml_plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = ml_plot_dir / "sales_forecast_evaluation.png"

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(test_df["order_date"], y_test, label="Actual Test Revenue", color="#111827", linewidth=2)
    ax.plot(
        test_df["order_date"],
        best_test_preds,
        label=f"{best_name} (Test RMSE=${results[best_name]['rmse']:,.0f})",
        color="#2563eb",
        linestyle="--",
    )
    fc_dates = pd.to_datetime(forecast_df["forecast_date"])
    ax.plot(
        fc_dates,
        forecast_df["predicted_revenue"],
        label=f"{horizon}-Day Forward Forecast",
        color="#10b981",
        linewidth=2,
    )
    ax.fill_between(
        fc_dates,
        forecast_df["lower_95"],
        forecast_df["upper_95"],
        color="#10b981",
        alpha=0.18,
        label="95% Confidence Band",
    )
    ax.set_title("Daily Revenue Forecasting: Test Evaluation & 30-Day Projection")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Revenue ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    logger.info("Forecasting complete. Best model=%s metrics=%s", best_name, results[best_name])
    return {
        "best_model": best_name,
        "test_days": int(test_days),
        "horizon_days": int(horizon),
        "residual_std": round(residual_std, 2),
        "models": results,
        "forecast_total_revenue": round(float(forecast_df["predicted_revenue"].sum()), 2),
        "forecast_avg_daily_revenue": round(float(forecast_df["predicted_revenue"].mean()), 2),
        "artifact_path": str(model_path),
        "forecast_csv_path": str(forecast_csv_path),
        "backtest_csv_path": str(backtest_csv_path),
        "plot_path": str(plot_path),
    }
