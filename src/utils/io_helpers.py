"""Safe file I/O utilities for CSV, Parquet, and JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.exceptions import ETLPipelineError

SUPPORTED_TABULAR_FORMATS = {".csv", ".parquet"}


def ensure_parent_dir(path: Path) -> Path:
    """Ensure the parent directory of ``path`` exists and return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """Persist a Pandas DataFrame to CSV or Parquet with error handling.

    Args:
        df: DataFrame to write.
        path: Destination file path ending in ``.csv`` or ``.parquet``.
        index: Whether to serialize the DataFrame index.

    Returns:
        Path to the written file.

    Raises:
        ETLPipelineError: If the file extension is unsupported or writing fails.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TABULAR_FORMATS:
        raise ETLPipelineError(
            "Unsupported tabular file format",
            details={"path": str(path), "suffix": suffix},
        )

    try:
        ensure_parent_dir(path)
        if suffix == ".csv":
            df.to_csv(path, index=index, encoding="utf-8")
        else:
            df.to_parquet(path, index=index)
        return path
    except Exception as exc:
        raise ETLPipelineError(
            "Failed to save DataFrame",
            details={"path": str(path), "error": str(exc)},
        ) from exc


def load_dataframe(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV or Parquet file into a Pandas DataFrame.

    Args:
        path: Source file path.
        parse_dates: Optional list of column names to parse as timestamps (CSV only).

    Returns:
        Loaded Pandas DataFrame.

    Raises:
        ETLPipelineError: If the file does not exist, has an unsupported suffix,
            or cannot be parsed.
    """
    if not path.exists():
        raise ETLPipelineError(
            "Input dataset file does not exist",
            details={"path": str(path)},
        )

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TABULAR_FORMATS:
        raise ETLPipelineError(
            "Unsupported tabular file format",
            details={"path": str(path), "suffix": suffix},
        )

    try:
        if suffix == ".csv":
            return pd.read_csv(path, parse_dates=parse_dates)
        return pd.read_parquet(path)
    except Exception as exc:
        raise ETLPipelineError(
            "Failed to load DataFrame",
            details={"path": str(path), "error": str(exc)},
        ) from exc


def save_json(data: dict[str, Any] | list[Any], path: Path, indent: int = 2) -> Path:
    """Write a JSON-serializable dictionary or list to disk."""
    try:
        ensure_parent_dir(path)
        with path.open("w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=indent, default=str)
        return path
    except Exception as exc:
        raise ETLPipelineError(
            "Failed to write JSON file",
            details={"path": str(path), "error": str(exc)},
        ) from exc


def load_json(path: Path) -> Any:
    """Read and deserialize a JSON file from disk."""
    if not path.exists():
        raise ETLPipelineError(
            "JSON file does not exist",
            details={"path": str(path)},
        )
    try:
        with path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception as exc:
        raise ETLPipelineError(
            "Failed to read JSON file",
            details={"path": str(path), "error": str(exc)},
        ) from exc
