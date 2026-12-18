"""Structured logging setup using Rich console output and optional file logging."""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_CONSOLE = Console()
_CONFIGURED = False


def get_console() -> Console:
    """Return the shared Rich console instance."""
    return _CONSOLE


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure root `script2video` logger once with Rich formatting."""
    global _CONFIGURED
    logger = logging.getLogger("script2video")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not _CONFIGURED:
        logger.handlers.clear()
        console_handler = RichHandler(
            console=_CONSOLE,
            show_time=True,
            show_level=True,
            show_path=False,
            rich_tracebacks=True,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console_handler)
        logger.propagate = False
        _CONFIGURED = True

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(log_file.resolve())
        existing = {
            getattr(h, "baseFilename", None)
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if resolved not in existing:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a namespaced child logger under `script2video`."""
    return logging.getLogger(f"script2video.{name}")
