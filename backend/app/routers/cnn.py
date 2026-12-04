"""CNN-specific capability and model endpoints."""
from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query

from .. import db
from ..legacy_service import LegacyRuntimeError, LegacyServiceError, get_service

router = APIRouter(prefix="/api/cnn", tags=["cnn"])

_cache = {"at": 0.0, "value": None}


@router.get("/status")
def cnn_status() -> dict:
    if _cache["value"] is not None and time.time() - _cache["at"] < 60:
        return _cache["value"]
    try:
        status = get_service().cnn_status()
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _cache["at"] = time.time()
    _cache["value"] = status
    return status


@router.get("/models")
def cnn_models() -> dict:
    models = [m for m in db.list_models(limit=500) if m["implementation"] == "network3"]
    return {"models": models}


@router.get("/inspect/{model_id}")
def cnn_inspect(
    model_id: str,
    split: str = Query("test", pattern="^(training|validation|test)$"),
    index: int = Query(0, ge=0),
) -> dict:
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    try:
        inspection = get_service().inspect_model(
            {
                "model_id": model["id"],
                "artifact_path": model["artifact_path"],
                "implementation": model["implementation"],
                "architecture": model["architecture"],
                "metadata": model["metadata"],
            },
            split=split,
            index=index,
            include_values=True,
            include_gradients=True,
            include_activations=True,
        )
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"model": model, "inspection": inspection}
