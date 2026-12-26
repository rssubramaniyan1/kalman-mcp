"""Shared pytest fixtures for Kalman Physics Sandbox test suites."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_store() -> None:
    """Guarantee every test starts with a clean in-memory sessions/runs store."""
    server.reset_store()
    yield
    server.reset_store()
