"""Customer churn classification models, evaluation plots, and risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config.settings import get_settings
from src.ml.features import (
    build_churn_training_dataset,
    build_current_churn_scoring_features,
)
from src.utils.exceptions import ModelInferenceError, ModelTrainingError
from src.utils.io_helpers import load_dataframe, save_dataframe
from src.utils.logger import get_logger

matplotlib.use("Agg")
logger = get_logger(__name__)

CHURN_NUMERIC_FEATURES = [
    "age",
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

CHURN_CATEGORICAL_FEATURES = ["region", "acquisition_channel", "loyalty_tier"]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CHURN_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CHURN_CATEGORICAL_FEATURES,
            ),
        ]
    )


def _classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def train_and_evaluate_churn(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost churn classifiers."""
    settings = get_settings()
    src_dir = processed_dir or settings.paths.data_processed_dir
    art_dir = artifacts_dir or settings.paths.models_artifacts_dir
    rpt_dir = reports_dir or settings.paths.models_reports_dir

    customers_df = load_dataframe(src_dir / "customers_clean.parquet")
    orders_df = load_dataframe(src_dir / "orders_clean.parquet")
    products_df = load_dataframe(src_dir / "products_clean.parquet")

    dataset, cutoff_date = build_churn_training_dataset(
        customers_df, orders_df, products_df, inactivity_days=settings.ml.churn_inactivity_days
    )
    if len(dataset) < 50 or dataset["is_churned"].nunique() < 2:
        raise ModelTrainingError(
            "Insufficient class diversity or sample count for churn modeling",
            {"rows": len(dataset), "classes": int(dataset["is_churned"].nunique())},
        )

    feature_cols = CHURN_NUMERIC_FEATURES + CHURN_CATEGORICAL_FEATURES
    X = dataset[feature_cols]
    y = dataset["is_churned"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.ml.test_size,
        random_state=settings.ml.random_seed,
        stratify=y,
    )

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    candidates: dict[str, Pipeline] = {
        "LogisticRegression": Pipeline(
            [
                ("prep", _build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=settings.ml.random_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "XGBClassifier": Pipeline(
            [
                ("prep", _build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=settings.ml.random_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }

    metrics_by_model: dict[str, dict[str, float]] = {}
    probs_by_model: dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics_by_model[name] = _classification_metrics(y_test, probs)
        probs_by_model[name] = probs

    best_name = max(candidates.keys(), key=lambda k: metrics_by_model[k]["roc_auc"])
    best_pipeline = candidates[best_name]

    # Diagnostic plots: ROC curve + Confusion Matrix
    ml_plot_dir = rpt_dir / "ml"
    ml_plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = ml_plot_dir / "churn_evaluation.png"

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for name, probs in probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={metrics_by_model[name]['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6)
    axes[0].set_title("Churn Prediction ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5)

    best_preds = (probs_by_model[best_name] >= 0.5).astype(int)
    cm = confusion_matrix(y_test, best_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title(f"Confusion Matrix ({best_name})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # Fit best model on full labeled cohort and score current customer base
    best_pipeline.fit(X, y)
    art_dir.mkdir(parents=True, exist_ok=True)
    model_path = art_dir / "churn_model.joblib"
    joblib.dump(
        {"pipeline": best_pipeline, "model_name": best_name, "features": feature_cols},
        model_path,
    )

    current_features = build_current_churn_scoring_features(customers_df, orders_df, products_df)
    current_probs = best_pipeline.predict_proba(current_features[feature_cols])[:, 1]
    current_features["churn_probability"] = np.round(current_probs, 4)
    current_features["churn_risk_tier"] = pd.cut(
        current_features["churn_probability"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    scores_path = save_dataframe(current_features, src_dir / "customer_churn_scores.parquet")

    logger.info("Churn modeling complete. Best model=%s metrics=%s", best_name, metrics_by_model[best_name])
    return {
        "best_model": best_name,
        "cutoff_date": str(cutoff_date.date()),
        "cohort_size": len(dataset),
        "cohort_churn_rate_pct": round(float(dataset["is_churned"].mean() * 100.0), 2),
        "models": metrics_by_model,
        "scored_customers": len(current_features),
        "high_risk_customers": int((current_features["churn_risk_tier"] == "High").sum()),
        "artifact_path": str(model_path),
        "scores_path": str(scores_path),
        "plot_path": str(plot_path),
    }


def predict_single_customer_churn(
    payload: dict[str, Any],
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Score a single customer feature dictionary using the persisted churn model."""
    settings = get_settings()
    artifact = model_path or (settings.paths.models_artifacts_dir / "churn_model.joblib")
    if not artifact.exists():
        raise ModelInferenceError("Churn model artifact not found", {"path": str(artifact)})

    bundle = joblib.load(artifact)
    pipeline = bundle["pipeline"]
    features = bundle["features"]
    df = pd.DataFrame([payload])[features]
    prob = float(pipeline.predict_proba(df)[0, 1])

    if prob >= 0.65:
        tier = "High"
    elif prob >= 0.35:
        tier = "Medium"
    else:
        tier = "Low"

    return {
        "model_name": bundle["model_name"],
        "churn_probability": round(prob, 4),
        "churn_risk_tier": tier,
    }
