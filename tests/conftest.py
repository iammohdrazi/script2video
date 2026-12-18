"""Shared pytest fixtures for script2video tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Return the root directory of the script2video project."""
    return Path(__file__).resolve().parent.parent
