"""Health, runtime and capability endpoints."""
from __future__ import annotations

import threading
import time

from fastapi import APIRouter

from ..config import LEGACY_SRC, runtime_summary
from ..legacy_service import LegacyRuntimeError, LegacyServiceError, get_service

router = APIRouter(prefix="/api", tags=["system"])

_cnn_cache: dict = {"at": 0.0, "value": None}
_cnn_lock = threading.Lock()


def _cnn_status_cached() -> dict:
    with _cnn_lock:
        if _cnn_cache["value"] is not None and time.time() - _cnn_cache["at"] < 60:
            return _cnn_cache["value"]
    try:
        value = get_service().cnn_status()
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        value = {"available": False, "error": str(exc)}
    with _cnn_lock:
        _cnn_cache["at"] = time.time()
        _cnn_cache["value"] = value
    return value


@router.get("/health")
def health() -> dict:
    summary = runtime_summary()
    return {
        "ok": True,
        "service": "neural-lab",
        "runtime": summary,
    }


@router.get("/legacy/status")
def legacy_status() -> dict:
    summary = runtime_summary()
    result = {
        "runtime": summary,
        "modules": {
            "network": {"path": str(LEGACY_SRC / "network.py"), "available": (LEGACY_SRC / "network.py").exists()},
            "network2": {"path": str(LEGACY_SRC / "network2.py"), "available": (LEGACY_SRC / "network2.py").exists()},
            "network3": {"path": str(LEGACY_SRC / "network3.py"), "available": (LEGACY_SRC / "network3.py").exists()},
            "mnist_loader": {"path": str(LEGACY_SRC / "mnist_loader.py"), "available": (LEGACY_SRC / "mnist_loader.py").exists()},
        },
        "cnn": _cnn_status_cached(),
    }
    try:
        result["service"] = get_service().ping()
        result["service_available"] = True
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        result["service"] = {"error": str(exc)}
        result["service_available"] = False
    return result


@router.get("/system")
def system_info() -> dict:
    return {
        "runtime": runtime_summary(),
        "legacy_modules": [
            {"name": "network.py", "role": "Basic feedforward network, SGD, backprop", "status": "native"},
            {"name": "network2.py", "role": "Cross-entropy, L2, improved initialization, JSON persistence", "status": "native"},
            {"name": "network3.py", "role": "Theano CNN, conv/pool, dropout, softmax", "status": "native (pure-Python Theano VM)"},
            {"name": "mnist_loader.py", "role": "Original MNIST loader", "status": "native"},
        ],
        "principles": [
            "Original source files are never modified.",
            "Training and inference run in an isolated Python 2.7 process.",
            "The backend orchestrates jobs and exposes real metrics; it does not implement neural-network algorithms.",
            "CNN intermediate tensors come from the original Theano graph.",
        ],
    }
