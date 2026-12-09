"""Domain-specific exception hierarchy for the E-Commerce BI & Predictive Platform."""

from __future__ import annotations

from typing import Any


class EcommercePlatformError(Exception):
    """Base exception for all platform errors with optional structured details."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the exception message along with any attached context."""
        if not self.details:
            return self.message
        detail_str = ", ".join(f"{key}={value!r}" for key, value in self.details.items())
        return f"{self.message} ({detail_str})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception information for structured logging or API responses."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(EcommercePlatformError):
    """Raised when required configuration or environment settings are invalid."""


class DataGenerationError(EcommercePlatformError):
    """Raised when synthetic dataset generation fails or receives invalid bounds."""


class DataValidationError(EcommercePlatformError):
    """Raised when schema, integrity, or business-rule validation fails."""


class ETLPipelineError(EcommercePlatformError):
    """Raised when extraction, transformation, or file I/O in ETL fails."""


class WarehouseConnectionError(EcommercePlatformError):
    """Raised when connecting to Snowflake or DuckDB fails."""


class SQLQueryExecutionError(EcommercePlatformError):
    """Raised when executing DDL, DML, or analytical SQL statements fails."""


class ModelTrainingError(EcommercePlatformError):
    """Raised when ML model training or evaluation encounters an unrecoverable error."""


class ModelInferenceError(EcommercePlatformError):
    """Raised when loading a model artifact or generating predictions fails."""


class AssistantQueryError(EcommercePlatformError):
    """Raised when the AI business assistant cannot parse or execute a query."""
