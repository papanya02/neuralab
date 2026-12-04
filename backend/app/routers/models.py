"""Model library, parameter inspection, prediction and import/export."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from .. import db
from ..config import ARTIFACTS_DIR, DATA_DIR
from ..legacy_service import LegacyRuntimeError, LegacyServiceError, get_service
from ..schemas import DatasetConfig, ExperimentCreate, ImportModelRequest, TrainingConfig
from ..validation import validate_experiment

router = APIRouter(prefix="/api/models", tags=["models"])


def _service_model(model: dict) -> dict:
    return {
        "model_id": model["id"],
        "artifact_path": model["artifact_path"],
        "implementation": model["implementation"],
        "architecture": model["architecture"],
        "metadata": model["metadata"],
    }


def _require_model(model_id: str) -> dict:
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not Path(model["artifact_path"]).exists():
        raise HTTPException(status_code=410, detail="Model artifact is missing from disk")
    return model


@router.get("")
def list_models(
    implementation: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict:
    models = db.list_models(limit=limit, offset=offset)
    if implementation:
        models = [m for m in models if m["implementation"] == implementation]
    return {"models": models}


@router.post("/import")
def import_model(payload: ImportModelRequest) -> dict:
    probe = ExperimentCreate(
        name=payload.name,
        architecture=payload.architecture,
        dataset=DatasetConfig(),
        training=TrainingConfig(),
    )
    validation = validate_experiment(probe)
    if not validation["valid"]:
        raise HTTPException(status_code=422, detail=validation)

    imports_dir = DATA_DIR / "imports"
    imports_dir.mkdir(parents=True, exist_ok=True)
    model_id = db.new_id("mdl")
    artifact_path = imports_dir / f"{model_id}.json"
    with open(artifact_path, "w", encoding="utf-8") as handle:
        json.dump(payload.artifact, handle)
    format_name = {
        "network": "neuralab-network-json",
        "network2": "network2-json",
        "network3": "neuralab-cnn-json",
    }[payload.implementation]
    model = db.create_model(
        model_id=model_id,
        name=payload.name,
        implementation=payload.implementation,
        architecture=payload.architecture.model_dump(),
        metadata={**payload.metadata, "imported": True},
        artifact_path=str(artifact_path),
        source_experiment_id=None,
        format_name=format_name,
        size_bytes=os.path.getsize(artifact_path),
    )
    return {"model": model, "validation": validation}


@router.get("/compare")
def compare_models(ids: str = Query(..., description="Comma-separated model ids")) -> dict:
    model_ids = [part.strip() for part in ids.split(",") if part.strip()]
    if len(model_ids) < 2:
        raise HTTPException(status_code=422, detail="Provide at least two model ids")
    service = get_service()
    overviews = []
    for model_id in model_ids:
        model = _require_model(model_id)
        try:
            overview = service.model_overview(_service_model(model), include_values=False)
        except (LegacyRuntimeError, LegacyServiceError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        overviews.append({"model": model, "overview": overview})

    baseline = overviews[0]["overview"]
    comparisons = []
    for index in range(len(baseline.get("layers", []))):
        row = {"layer": index}
        base_layer = baseline["layers"][index]
        row["baseline"] = {
            "weight_stats": base_layer.get("weight_stats"),
            "bias_stats": base_layer.get("bias_stats"),
        }
        variants = []
        for item in overviews[1:]:
            layers = item["overview"].get("layers", [])
            if index >= len(layers):
                variants.append({"model_id": item["model"]["id"], "missing": True})
                continue
            layer = layers[index]
            w0 = (base_layer.get("weight_stats") or {}).get("mean")
            w1 = (layer.get("weight_stats") or {}).get("mean")
            n0 = (base_layer.get("weight_stats") or {}).get("norm")
            n1 = (layer.get("weight_stats") or {}).get("norm")
            b0 = (base_layer.get("bias_stats") or {}).get("mean")
            b1 = (layer.get("bias_stats") or {}).get("mean")
            variants.append({
                "model_id": item["model"]["id"],
                "weight_mean_delta": None if w0 is None or w1 is None else w1 - w0,
                "weight_norm_delta": None if n0 is None or n1 is None else n1 - n0,
                "bias_mean_delta": None if b0 is None or b1 is None else b1 - b0,
                "weight_stats": layer.get("weight_stats"),
                "bias_stats": layer.get("bias_stats"),
            })
        row["variants"] = variants
        comparisons.append(row)
    return {"models": [item["model"] for item in overviews], "overviews": overviews, "comparisons": comparisons}


@router.get("/{model_id}")
def get_model(model_id: str) -> dict:
    return {"model": _require_model(model_id)}


@router.get("/{model_id}/overview")
def model_overview(
    model_id: str,
    layer: int | None = Query(None, ge=0),
    include_values: bool = Query(True),
) -> dict:
    model = _require_model(model_id)
    try:
        overview = get_service().model_overview(
            _service_model(model), layer=layer, include_values=include_values
        )
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"model": model, "overview": overview}


@router.get("/{model_id}/inspect")
def inspect_model(
    model_id: str,
    split: str = Query("test", pattern="^(training|validation|test)$"),
    index: int = Query(0, ge=0),
    layer: int | None = Query(None, ge=0),
    include_values: bool = Query(True),
    include_gradients: bool = Query(True),
    include_activations: bool = Query(True),
) -> dict:
    model = _require_model(model_id)
    try:
        inspection = get_service().inspect_model(
            _service_model(model),
            split=split,
            index=index,
            layer=layer,
            include_values=include_values,
            include_gradients=include_gradients,
            include_activations=include_activations,
        )
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"model": model, "inspection": inspection}


@router.get("/{model_id}/predict")
def predict(
    model_id: str,
    split: str = Query("test", pattern="^(training|validation|test)$"),
    index: int = Query(0, ge=0),
) -> dict:
    model = _require_model(model_id)
    try:
        result = get_service().predict(_service_model(model), split=split, index=index)
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"model": model, "result": result}


@router.get("/{model_id}/download")
def download_model(model_id: str) -> FileResponse:
    model = _require_model(model_id)
    suffix = Path(model["artifact_path"]).suffix or ".json"
    filename = f"{model['name'].replace(' ', '_')}{suffix}"
    return FileResponse(
        model["artifact_path"],
        media_type="application/json",
        filename=filename,
    )


@router.delete("/{model_id}")
def delete_model(model_id: str) -> dict:
    model = db.delete_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    path = Path(model["artifact_path"])
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(DATA_DIR.resolve()) and resolved.exists():
            resolved.unlink()
    except Exception:
        pass
    return {"deleted": model_id}
