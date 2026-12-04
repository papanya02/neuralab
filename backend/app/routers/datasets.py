"""MNIST dataset workspace endpoints backed by the original loader."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..legacy_service import LegacyRuntimeError, LegacyServiceError, get_service

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("")
def list_datasets() -> dict:
    return {
        "datasets": [
            {
                "name": "mnist",
                "title": "MNIST",
                "source": "src/mnist_loader.py",
                "available": True,
                "description": "70,000 handwritten digit images, 28x28, split 50k/10k/10k by the original loader.",
                "input_dim": 784,
                "classes": 10,
            }
        ]
    }


@router.get("/mnist/summary")
def mnist_summary() -> dict:
    try:
        return get_service().dataset_summary()
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/mnist/samples")
def mnist_samples(
    split: str = Query("test", pattern="^(training|validation|test)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(12, ge=1, le=60),
) -> dict:
    try:
        return get_service().dataset_samples(split, offset, limit)
    except (LegacyRuntimeError, LegacyServiceError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
