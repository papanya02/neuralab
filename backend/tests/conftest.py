"""Shared pytest fixtures for Neural Lab backend tests."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate tests from the developer's real .neuralab data directory. This must be
# set before backend.app.config is imported.
TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="neuralab-test-"))
os.environ["NEURALAB_DATA_DIR"] = str(TEST_DATA_DIR)
os.environ.setdefault("PYTHONPATH", str(ROOT))

PYTHON27 = ROOT / ".runtime" / "python27" / "python.exe"
PROBE = ROOT / "backend" / "tests" / "legacy_probe.py"


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    shutil.rmtree(TEST_DATA_DIR, ignore_errors=True)


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def python27() -> str:
    if not PYTHON27.exists():
        pytest.skip(f"Python 2.7 runtime not found at {PYTHON27}")
    return str(PYTHON27)


@pytest.fixture(scope="session")
def probe_path() -> Path:
    return PROBE


@pytest.fixture(scope="session")
def legacy_env() -> dict[str, str]:
    env = os.environ.copy()
    env["THEANO_FLAGS"] = (
        "device=cpu,floatX=float32,cxx=,compiledir="
        + (ROOT / ".runtime" / "theano-cache").as_posix()
    )
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from backend.app.main import app

    with TestClient(app) as test_client:
        yield test_client
