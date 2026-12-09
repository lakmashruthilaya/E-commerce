"""Structured logging configuration with console and rotating file handlers."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config.settings import get_settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str | None = None,
    log_file: Path | None = None,
) -> logging.Logger:
    """Create or retrieve a configured logger with console and rotating file output.

    Args:
        name: Hierarchical logger name (typically ``__name__``).
        level: Optional override for log level (e.g., ``"DEBUG"``, ``"INFO"``).
        log_file: Optional path override for the rotating log file.

    Returns:
        Configured ``logging.Logger`` instance without duplicate handlers.
    """
    settings = get_settings()
    resolved_level_name = (level or settings.log_level).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    target_log_file = log_file or (settings.paths.logs_dir / "platform.log")
    target_log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        filename=target_log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(resolved_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
