"""RFM customer segmentation using StandardScaler and K-Means clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config.settings import get_settings
from src.ml.features import build_rfm_features
from src.utils.exceptions import ModelTrainingError
from src.utils.io_helpers import load_dataframe, save_dataframe
from src.utils.logger import get_logger

matplotlib.use("Agg")
logger = get_logger(__name__)


def _assign_segment_names(rfm_df: pd.DataFrame) -> dict[int, str]:
    """Rank clusters by composite value (high monetary/frequency, low recency) and label."""
    summary = rfm_df.groupby("cluster_id", as_index=False).agg(
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    )
    # Composite value score: higher monetary & frequency, lower recency
    summary["value_score"] = (
        summary["avg_monetary"].rank(pct=True)
        + summary["avg_frequency"].rank(pct=True)
        + (1.0 - summary["avg_recency"].rank(pct=True))
    )
    summary = summary.sort_values("value_score", ascending=False).reset_index(drop=True)

    ordered_labels = [
        "Champions",
        "Loyal Regulars",
        "Potential Loyalists",
        "At-Risk / Hibernating",
        "Occasional Low-Spend",
        "New / Low-Engagement",
        "Dormant Value",
    ]
    return {
        int(row["cluster_id"]): ordered_labels[idx] if idx < len(ordered_labels) else f"Segment {idx + 1}"
        for idx, row in summary.iterrows()
    }


def train_and_evaluate_segmentation(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Elbow & Silhouette analysis, fit K-Means RFM clusters, and save profiles."""
    settings = get_settings()
    src_dir = processed_dir or settings.paths.data_processed_dir
    art_dir = artifacts_dir or settings.paths.models_artifacts_dir
    rpt_dir = reports_dir or settings.paths.models_reports_dir

    customers_df = load_dataframe(src_dir / "customers_clean.parquet")
    orders_df = load_dataframe(src_dir / "orders_clean.parquet")
    rfm_df = build_rfm_features(customers_df, orders_df)

    if len(rfm_df) < 20:
        raise ModelTrainingError("Insufficient customers for RFM segmentation", {"rows": len(rfm_df)})

    X_raw = np.column_stack(
        [
            np.log1p(rfm_df["recency_days"].to_numpy()),
            np.log1p(rfm_df["frequency"].to_numpy()),
            np.log1p(rfm_df["monetary"].to_numpy()),
        ]
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    k_candidates = list(
        range(settings.ml.segmentation_min_k, min(settings.ml.segmentation_max_k + 1, len(rfm_df)))
    )
    k_metrics: list[dict[str, float]] = []
    fitted_models: dict[int, KMeans] = {}

    for k in k_candidates:
        km = KMeans(n_clusters=k, random_state=settings.ml.random_seed, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_metrics.append({"k": int(k), "inertia": round(float(km.inertia_), 2), "silhouette": round(sil, 4)})
        fitted_models[k] = km

    best_entry = max(k_metrics, key=lambda item: item["silhouette"])
    best_k = int(best_entry["k"])
    best_km = fitted_models[best_k]

    rfm_df["cluster_id"] = best_km.predict(X_scaled)
    label_map = _assign_segment_names(rfm_df)
    rfm_df["segment_name"] = rfm_df["cluster_id"].map(label_map)

    segments_path = save_dataframe(rfm_df, src_dir / "customer_segments.parquet")

    art_dir.mkdir(parents=True, exist_ok=True)
    model_path = art_dir / "segmentation_model.joblib"
    joblib.dump({"scaler": scaler, "kmeans": best_km, "label_map": label_map}, model_path)

    # Diagnostic Plot: Silhouette Curve & PCA 2D Cluster Projection
    pca = PCA(n_components=2, random_state=settings.ml.random_seed)
    coords = pca.fit_transform(X_scaled)
    rfm_df["pca_1"] = coords[:, 0]
    rfm_df["pca_2"] = coords[:, 1]

    ml_plot_dir = rpt_dir / "ml"
    ml_plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = ml_plot_dir / "customer_segmentation.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ks = [m["k"] for m in k_metrics]
    sils = [m["silhouette"] for m in k_metrics]
    axes[0].plot(ks, sils, marker="o", color="#2563eb")
    axes[0].axvline(best_k, color="#10b981", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("Silhouette Score vs Number of Clusters (k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend()

    sns.scatterplot(
        data=rfm_df,
        x="pca_1",
        y="pca_2",
        hue="segment_name",
        alpha=0.75,
        s=35,
        ax=axes[1],
    )
    axes[1].set_title(f"Customer RFM Segments (k={best_k}, PCA Projection)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    profile = (
        rfm_df.groupby("segment_name", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .sort_values("avg_monetary", ascending=False)
        .round(2)
    )

    logger.info("Segmentation complete: best_k=%d silhouette=%.4f", best_k, best_entry["silhouette"])
    return {
        "best_k": best_k,
        "best_silhouette": best_entry["silhouette"],
        "k_selection_metrics": k_metrics,
        "segment_profiles": profile.to_dict(orient="records"),
        "artifact_path": str(model_path),
        "segments_path": str(segments_path),
        "plot_path": str(plot_path),
    }
