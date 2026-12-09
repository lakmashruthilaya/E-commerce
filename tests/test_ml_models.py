"""End-to-end tests for ML forecasting, churn prediction, and RFM segmentation."""

from __future__ import annotations

from pathlib import Path

from src.data_generation.generator import GeneratorConfig, generate_all_datasets
from src.etl.cleaner import run_cleaning_pipeline
from src.ml.churn import predict_single_customer_churn
from src.ml.evaluate import run_all_ml_pipelines


def test_ml_pipelines_train_evaluate_and_predict(tmp_path: Path) -> None:
    """All three ML pipelines should train, persist artifacts, and produce valid metrics."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    rpt_dir = tmp_path / "reports"

    cfg = GeneratorConfig(num_customers=300, num_products=36, num_orders=2400, random_seed=42)
    generate_all_datasets(config=cfg, output_dir=raw_dir)
    run_cleaning_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, report_path=rpt_dir / "clean.json")

    metrics = run_all_ml_pipelines(processed_dir=proc_dir, artifacts_dir=art_dir, reports_dir=rpt_dir)

    # Forecasting assertions
    fc = metrics["forecasting"]
    assert fc["best_model"] in {"RidgeRegression", "RandomForestRegressor", "XGBRegressor"}
    assert fc["forecast_total_revenue"] > 0
    assert Path(fc["artifact_path"]).exists()
    assert Path(fc["forecast_csv_path"]).exists()
    assert Path(fc["plot_path"]).exists()

    # Churn assertions
    ch = metrics["churn"]
    assert ch["best_model"] in {"LogisticRegression", "RandomForestClassifier", "XGBClassifier"}
    assert 0.0 <= ch["models"][ch["best_model"]]["roc_auc"] <= 1.0
    assert Path(ch["artifact_path"]).exists()
    assert Path(ch["scores_path"]).exists()
    assert Path(ch["plot_path"]).exists()

    # Single-customer live churn inference
    pred = predict_single_customer_churn(
        {
            "age": 34,
            "region": "North America",
            "acquisition_channel": "Organic Search",
            "loyalty_tier": "Bronze",
            "tenure_days": 400,
            "recency_days": 110,
            "frequency": 2,
            "monetary": 115.0,
            "avg_order_value": 57.5,
            "avg_discount_pct": 0.05,
            "avg_delivery_days": 7.0,
            "return_cancel_rate": 0.25,
            "category_diversity": 1,
            "total_items": 3,
            "order_rate_per_month": 0.15,
        },
        model_path=Path(ch["artifact_path"]),
    )
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["churn_risk_tier"] in {"Low", "Medium", "High"}

    # Segmentation assertions
    seg = metrics["segmentation"]
    assert 3 <= seg["best_k"] <= 7
    assert -1.0 <= seg["best_silhouette"] <= 1.0
    assert len(seg["segment_profiles"]) == seg["best_k"]
    assert Path(seg["artifact_path"]).exists()
    assert Path(seg["segments_path"]).exists()
    assert Path(seg["plot_path"]).exists()
