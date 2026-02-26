# =============================================================================
# logger.py - Structured Logging Module
# =============================================================================
"""
Provides structured JSON logging with log sanitization, rotating file handlers,
and configurable log levels for the Intent-Based Academic Chatbot.
"""

import logging
import logging.handlers
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class LogSanitizer:
    """Sanitizes log messages to prevent injection and redact sensitive data."""

    MAX_MESSAGE_LENGTH: int = 2000
    PII_PATTERNS: list = [
        (re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'), '[EMAIL_REDACTED]'),
        (re.compile(r'\b\d{10,12}\b'), '[PHONE_REDACTED]'),
        (re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'), '[CARD_REDACTED]'),
    ]

    @classmethod
    def sanitize(cls, message: str) -> str:
        """Sanitize a log message by truncating and redacting PII."""
        if len(message) > cls.MAX_MESSAGE_LENGTH:
            message = message[:cls.MAX_MESSAGE_LENGTH] + "...[TRUNCATED]"
        for pattern, replacement in cls.PII_PATTERNS:
            message = pattern.sub(replacement, message)
        # Remove control characters
        message = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', message)
        return message


class JSONFormatter(logging.Formatter):
    """Formats log records as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": LogSanitizer.sanitize(record.getMessage()),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        if hasattr(record, 'extra_data'):
            log_entry["data"] = record.extra_data
        return json.dumps(log_entry, default=str)


def setup_logger(
    name: str = "intent_chatbot",
    log_dir: str = "logs",
    level: str = "INFO",
    max_bytes: int = 10_485_760,
    backup_count: int = 5,
    console_output: bool = True,
) -> logging.Logger:
    """
    Configure and return a structured logger with file and console handlers.

    Args:
        name: Logger name.
        log_dir: Directory path for log files.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        max_bytes: Maximum size per log file before rotation.
        backup_count: Number of rotated log files to keep.
        console_output: Whether to also log to console.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Rotating file handler with JSON formatting
    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_path / f"{name}.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(JSONFormatter())
    logger.addHandler(file_handler)

    # Console handler with simple formatting
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str = "intent_chatbot") -> logging.Logger:
    """Get an existing logger by name or create a default one."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
