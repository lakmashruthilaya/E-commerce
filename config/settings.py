"""Centralized configuration management for the E-Commerce BI & Predictive Platform.

Uses Pydantic settings and python-dotenv to provide typed, environment-driven
configuration for paths, Snowflake warehouse connectivity, ML defaults, and API/AI keys.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class PathSettings(BaseSettings):
    """Filesystem paths for data, models, SQL scripts, and logs."""

    base_dir: Path = PROJECT_ROOT
    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_exports_dir: Path = PROJECT_ROOT / "data" / "exports"
    logs_dir: Path = PROJECT_ROOT / "logs"
    models_artifacts_dir: Path = PROJECT_ROOT / "models" / "artifacts"
    models_reports_dir: Path = PROJECT_ROOT / "models" / "reports"
    sql_ddl_dir: Path = PROJECT_ROOT / "sql" / "ddl"
    sql_dml_dir: Path = PROJECT_ROOT / "sql" / "dml"
    sql_analytics_dir: Path = PROJECT_ROOT / "sql" / "analytics"
    duckdb_path: Path = PROJECT_ROOT / "data" / "warehouse.duckdb"

    def ensure_directories(self) -> None:
        """Create all runtime directories if they do not already exist."""
        for directory in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.data_exports_dir,
            self.logs_dir,
            self.models_artifacts_dir,
            self.models_reports_dir,
            self.sql_ddl_dir,
            self.sql_dml_dir,
            self.sql_analytics_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class SnowflakeSettings(BaseSettings):
    """Connection parameters for the Snowflake cloud data warehouse."""

    model_config = SettingsConfigDict(env_prefix="SNOWFLAKE_", extra="ignore")

    account: str = Field(default="your_account_identifier")
    user: str = Field(default="your_username")
    password: str = Field(default="your_password")
    role: str = Field(default="ACCOUNTADMIN")
    warehouse: str = Field(default="COMPUTE_WH")
    database: str = Field(default="ECOMMERCE_BI_DW")
    schema_name: str = Field(default="ANALYTICS", alias="SNOWFLAKE_SCHEMA")

    def is_configured(self) -> bool:
        """Return True when real non-placeholder Snowflake credentials are present."""
        placeholders = {"", "your_account_identifier", "your_username", "your_password"}
        return (
            self.account.strip() not in placeholders
            and self.user.strip() not in placeholders
            and self.password.strip() not in placeholders
        )


class MLSettings(BaseSettings):
    """Hyperparameters and split rules for forecasting, churn, and segmentation."""

    random_seed: int = Field(default=42, ge=0)
    test_size: float = Field(default=0.2, gt=0.0, lt=0.5)
    forecast_horizon_days: int = Field(default=30, ge=7, le=180)
    churn_inactivity_days: int = Field(default=90, ge=30, le=365)
    segmentation_min_k: int = Field(default=3, ge=2)
    segmentation_max_k: int = Field(default=7, ge=3)


class APISettings(BaseSettings):
    """Configuration for FastAPI and optional external LLM providers."""

    host: str = Field(default="127.0.0.1", alias="API_HOST")
    port: int = Field(default=8000, alias="API_PORT", ge=1, le=65535)
    llm_provider: str = Field(default="none", alias="LLM_PROVIDER")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")


class Settings(BaseSettings):
    """Root settings object aggregating all subsystem configurations."""

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    random_seed: int = Field(default=42, alias="RANDOM_SEED")

    paths: PathSettings = Field(default_factory=PathSettings)
    snowflake: SnowflakeSettings = Field(default_factory=SnowflakeSettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    api: APISettings = Field(default_factory=APISettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance and ensure directories exist."""
    settings = Settings()
    settings.paths.ensure_directories()
    return settings
