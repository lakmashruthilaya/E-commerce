"""Snowflake data warehouse connector and SQL execution wrapper."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import snowflake.connector

from config.settings import SnowflakeSettings, get_settings
from src.utils.exceptions import SQLQueryExecutionError, WarehouseConnectionError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SnowflakeClient:
    """Managed wrapper around ``snowflake-connector-python``."""

    def __init__(self, settings: SnowflakeSettings | None = None) -> None:
        self.settings = settings or get_settings().snowflake

    def validate_configuration(self) -> None:
        """Raise WarehouseConnectionError if real Snowflake credentials are missing."""
        if not self.settings.is_configured():
            raise WarehouseConnectionError(
                "Snowflake credentials are not configured in environment variables",
                {"database": self.settings.database, "schema": self.settings.schema_name},
            )

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Open a Snowflake connection and ensure it closes cleanly."""
        self.validate_configuration()
        conn = None
        try:
            conn = snowflake.connector.connect(
                account=self.settings.account,
                user=self.settings.user,
                password=self.settings.password,
                role=self.settings.role,
                warehouse=self.settings.warehouse,
                database=self.settings.database,
                schema=self.settings.schema_name,
            )
            yield conn
        except WarehouseConnectionError:
            raise
        except Exception as exc:
            raise WarehouseConnectionError(
                "Failed to connect to Snowflake",
                {"error": str(exc), "account": self.settings.account},
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def execute_query(self, sql: str, params: tuple[Any, ...] | None = None) -> pd.DataFrame:
        """Execute a SELECT query on Snowflake and return results as a DataFrame."""
        with self.connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(sql, params) if params else cursor.execute(sql)
                columns = [desc[0].lower() for desc in (cursor.description or [])]
                rows = cursor.fetchall()
                return pd.DataFrame(rows, columns=columns)
            except Exception as exc:
                raise SQLQueryExecutionError(
                    "Snowflake SQL execution failed",
                    {"error": str(exc)},
                ) from exc
            finally:
                cursor.close()

    def execute_script(self, sql_file: Path) -> None:
        """Execute a multi-statement DDL/DML SQL script on Snowflake."""
        if not sql_file.exists():
            raise SQLQueryExecutionError("SQL script file not found", {"path": str(sql_file)})
        sql_text = sql_file.read_text(encoding="utf-8")
        statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]

        with self.connection() as conn:
            cursor = conn.cursor()
            try:
                for stmt in statements:
                    cursor.execute(stmt)
                logger.info("Executed Snowflake SQL script: %s (%d statements)", sql_file.name, len(statements))
            except Exception as exc:
                raise SQLQueryExecutionError(
                    "Snowflake script execution failed",
                    {"file": str(sql_file), "error": str(exc)},
                ) from exc
            finally:
                cursor.close()
