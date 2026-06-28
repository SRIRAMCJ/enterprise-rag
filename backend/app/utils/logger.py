"""
Logging utility for the Enterprise RAG Knowledge Assistant.

Provides a centrally configured logger with consistent formatting
across all modules.
"""

import logging
import sys
import time
from typing import Optional

from app.config import get_settings


def get_logger(name: str) -> logging.Logger:
    """Create and return a logger with the given *name*.

    The logger is configured according to the application settings
    (log level and format).  A ``StreamHandler`` writing to *stdout*
    is attached the first time the logger is created.

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        A ready-to-use logger instance.
    """
    settings = get_settings()

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers when called multiple times
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
        formatter = logging.Formatter(settings.log_format)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    return logger


class Timer:
    """Context-manager that measures elapsed wall-clock time.

    Usage::

        with Timer("embedding") as t:
            result = embed(texts)
        logger.info("Embedding took %.2f seconds", t.elapsed)
    """

    def __init__(self, label: str = "operation") -> None:
        self.label = label
        self.start: Optional[float] = None
        self.elapsed: Optional[float] = None

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.elapsed = time.perf_counter() - self.start
