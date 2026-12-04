"""Runtime paths and environment configuration for Neural Lab."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# backend/app/config.py -> repository root is three parents up.
ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"

# When packaged by PyInstaller, read-only resources (original source, MNIST,
# workers, built frontend, bundled Python 2.7) live next to the executable in
# the bundle directory. Data and caches stay in a writable per-user directory.
FROZEN = bool(getattr(sys, "frozen", False))
RESOURCE_ROOT = Path(
    os.environ.get("NEURALAB_RESOURCE_ROOT")
    or getattr(sys, "_MEIPASS", None)
    or ROOT
)

LEGACY_SRC = RESOURCE_ROOT / "src"
LEGACY_DATA = RESOURCE_ROOT / "data"
MNIST_PATH = LEGACY_DATA / "mnist.pkl.gz"
WORKERS_DIR = RESOURCE_ROOT / "backend" / "workers"
FRONTEND_DIST = RESOURCE_ROOT / "frontend" / "dist"


def _default_data_dir() -> Path:
    if not FROZEN:
        return ROOT / ".neuralab"
    base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
    return Path(base) / "NeuralLab"


DATA_DIR = Path(os.environ.get("NEURALAB_DATA_DIR") or _default_data_dir())
ARTIFACTS_DIR = DATA_DIR / "artifacts"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = DATA_DIR / "neuralab.db"

RUNTIME_DIR = RESOURCE_ROOT / ".runtime"
PYTHON27 = Path(
    os.environ.get(
        "NEURALAB_PYTHON27",
        (RESOURCE_ROOT / "python27" / "python.exe")
        if FROZEN
        else (RUNTIME_DIR / "python27" / "python.exe"),
    )
)
THEANO_CACHE = (DATA_DIR / "theano-cache") if FROZEN else (RUNTIME_DIR / "theano-cache")

SERVICE_SCRIPT = WORKERS_DIR / "legacy_service.py"
TRAIN_SCRIPT = WORKERS_DIR / "train_worker.py"

# Theano 0.7 needs a C++ compiler for its C VM. We deliberately run the
# original source through Theano's pure-Python VM so no source edits are
# required and no compiler toolchain is assumed.
# Theano parses THEANO_FLAGS with its own config parser, which treats
# backslashes as escapes. Use forward slashes so a Windows path such as
# C:\Users\... is not mangled into a directory in the current working tree.
THEANO_FLAGS = os.environ.get(
    "NEURALAB_THEANO_FLAGS",
    f"device=cpu,floatX=float32,cxx=,compiledir={THEANO_CACHE.as_posix()}",
)

SUPPORTED_DATASETS = {"mnist"}
SUPPORTED_IMPLEMENTATIONS = {"network", "network2", "network3"}


def ensure_dirs() -> None:
    for path in (DATA_DIR, ARTIFACTS_DIR, EXPORTS_DIR, THEANO_CACHE):
        path.mkdir(parents=True, exist_ok=True)


def worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["THEANO_FLAGS"] = THEANO_FLAGS
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"
    # Never write .pyc files into the immutable src/ tree.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Keep the original source directory first on the import path.
    env["PYTHONPATH"] = str(LEGACY_SRC)
    # Workers resolve src/ and data/ from the bundle, not from their own path.
    env["NEURALAB_RESOURCE_ROOT"] = str(RESOURCE_ROOT)
    return env


def python27_available() -> bool:
    return PYTHON27.exists()


def runtime_summary() -> dict:
    return {
        "python27": str(PYTHON27),
        "python27_available": python27_available(),
        "legacy_src": str(LEGACY_SRC),
        "mnist_path": str(MNIST_PATH),
        "mnist_available": MNIST_PATH.exists(),
        "theano_flags": THEANO_FLAGS,
        "host_python": sys.version.split()[0],
        "data_dir": str(DATA_DIR),
        "resource_root": str(RESOURCE_ROOT),
        "frozen": FROZEN,
    }
