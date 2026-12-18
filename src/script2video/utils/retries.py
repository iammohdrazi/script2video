"""Retry helpers and CUDA out-of-memory detection."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from script2video.utils.logging import get_logger

T = TypeVar("T")
logger = get_logger("retries")


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents a CUDA out-of-memory failure."""
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    message = str(exc).lower()
    return (
        "cuda out of memory" in message
        or "cublas_status_alloc_failed" in message
        or "cudnn_status_alloc_failed" in message
        or ("out of memory" in message and "cuda" in message)
    )


def run_with_retries(
    operation: Callable[[], T],
    max_retries: int,
    delay_seconds: float = 2.0,
    description: str = "operation",
    non_retryable: Callable[[BaseException], bool] | None = None,
) -> T:
    """Execute `operation`, retrying transient failures up to `max_retries` times."""
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if non_retryable is not None and non_retryable(exc):
                raise
            if attempt >= max_retries:
                raise
            attempt += 1
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                description,
                attempt,
                max_retries,
                exc,
                delay_seconds,
            )
            time.sleep(delay_seconds)
