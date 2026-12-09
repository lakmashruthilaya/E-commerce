"""Unit tests for configuration settings, custom exceptions, logging, and I/O helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from config.settings import Settings, SnowflakeSettings, get_settings
from src.utils.exceptions import (
    DataValidationError,
    EcommercePlatformError,
    ETLPipelineError,
)
from src.utils.io_helpers import (
    ensure_parent_dir,
    load_dataframe,
    load_json,
    save_dataframe,
    save_json,
)
from src.utils.logger import get_logger


def test_settings_defaults_and_directories(tmp_path: Path) -> None:
    """Settings should expose default ML/API values and create configured directories."""
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.ml.random_seed == 42
    assert settings.paths.data_raw_dir.exists()
    assert settings.paths.logs_dir.exists()
    assert settings.paths.models_artifacts_dir.exists()


def test_snowflake_is_configured_detection() -> None:
    """Placeholder Snowflake values must report unconfigured; real values report configured."""
    default_sf = SnowflakeSettings()
    assert default_sf.is_configured() is False

    real_sf = SnowflakeSettings(
        account="xy12345.us-east-1",
        user="bi_service",
        password="strong-password",
    )
    assert real_sf.is_configured() is True


def test_custom_exception_formatting_and_serialization() -> None:
    """Domain exceptions should include structured details in both str() and to_dict()."""
    err = DataValidationError("Missing required column", details={"column": "order_id"})
    assert isinstance(err, EcommercePlatformError)
    assert "Missing required column" in str(err)
    assert "order_id" in str(err)
    payload = err.to_dict()
    assert payload == {
        "error_type": "DataValidationError",
        "message": "Missing required column",
        "details": {"column": "order_id"},
    }


def test_logger_writes_to_file_without_duplicate_handlers(tmp_path: Path) -> None:
    """Calling get_logger multiple times should not duplicate handlers and should log to file."""
    log_path = tmp_path / "test_module.log"
    logger_name = f"tests.logger.{tmp_path.name}"

    logger1 = get_logger(logger_name, level="DEBUG", log_file=log_path)
    handler_count = len(logger1.handlers)
    logger2 = get_logger(logger_name, level="DEBUG", log_file=log_path)

    assert logger1 is logger2
    assert len(logger2.handlers) == handler_count
    assert handler_count == 2

    logger1.info("Module 2 logger verification message")
    for handler in logger1.handlers:
        handler.flush()

    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "Module 2 logger verification message" in content
    assert logging.getLevelName(logger1.level) == "DEBUG"


def test_dataframe_csv_and_parquet_roundtrip(tmp_path: Path) -> None:
    """save_dataframe and load_dataframe should roundtrip both CSV and Parquet files."""
    df = pd.DataFrame({"order_id": [1, 2], "amount": [19.5, 42.0]})

    csv_path = save_dataframe(df, tmp_path / "nested" / "sample.csv")
    loaded_csv = load_dataframe(csv_path)
    pd.testing.assert_frame_equal(df, loaded_csv)

    pq_path = save_dataframe(df, tmp_path / "nested" / "sample.parquet")
    loaded_pq = load_dataframe(pq_path)
    pd.testing.assert_frame_equal(df, loaded_pq)


def test_io_helpers_errors_on_missing_or_invalid_format(tmp_path: Path) -> None:
    """I/O helpers should raise ETLPipelineError for missing files or bad extensions."""
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(ETLPipelineError):
        save_dataframe(df, tmp_path / "bad.xlsx")

    with pytest.raises(ETLPipelineError):
        load_dataframe(tmp_path / "does_not_exist.csv")

    with pytest.raises(ETLPipelineError):
        load_json(tmp_path / "missing.json")


def test_json_roundtrip_and_ensure_parent_dir(tmp_path: Path) -> None:
    """save_json and load_json should roundtrip dictionaries and create parent directories."""
    target = ensure_parent_dir(tmp_path / "a" / "b" / "metrics.json")
    assert target.parent.exists()

    payload = {"accuracy": 0.91, "rows": 100}
    save_json(payload, target)
    assert load_json(target) == payload
