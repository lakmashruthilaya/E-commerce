"""Unified ML evaluation orchestrator persisting verified model metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.settings import get_settings
from src.ml.churn import train_and_evaluate_churn
from src.ml.forecasting import train_and_evaluate_forecasting
from src.ml.segmentation import train_and_evaluate_segmentation
from src.utils.io_helpers import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_all_ml_pipelines(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate forecasting, churn, and segmentation pipelines."""
    settings = get_settings()
    src_dir = processed_dir or settings.paths.data_processed_dir
    art_dir = artifacts_dir or settings.paths.models_artifacts_dir
    rpt_dir = reports_dir or settings.paths.models_reports_dir

    forecast_res = train_and_evaluate_forecasting(
        processed_dir=src_dir, artifacts_dir=art_dir, reports_dir=rpt_dir
    )
    churn_res = train_and_evaluate_churn(
        processed_dir=src_dir, artifacts_dir=art_dir, reports_dir=rpt_dir
    )
    seg_res = train_and_evaluate_segmentation(
        processed_dir=src_dir, artifacts_dir=art_dir, reports_dir=rpt_dir
    )

    summary = {
        "forecasting": forecast_res,
        "churn": churn_res,
        "segmentation": seg_res,
    }
    save_json(summary, rpt_dir / "ml_metrics.json")
    logger.info("All ML pipelines finished and metrics saved to %s", rpt_dir / "ml_metrics.json")
    return summary
