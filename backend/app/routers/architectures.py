"""Architecture validation and saved architecture presets."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .. import db
from ..schemas import ArchitectureSave, DatasetConfig, ExperimentCreate, TrainingConfig
from ..validation import validate_experiment

router = APIRouter(prefix="/api/architectures", tags=["architectures"])


@router.post("/validate")
def validate(config: ExperimentCreate) -> dict:
    return validate_experiment(config)


@router.get("/presets")
def presets() -> dict:
    return {
        "presets": [
            {
                "id": "network2-30",
                "name": "Network2 · 30 hidden",
                "implementation": "network2",
                "architecture": {
                    "implementation": "network2",
                    "sizes": [784, 30, 10],
                    "layers": [],
                    "activation": "sigmoid",
                    "cost": "cross_entropy",
                    "initialization": "default",
                },
                "note": "The book's baseline: one 30-neuron hidden layer, cross-entropy, L2 available.",
            },
            {
                "id": "network2-100",
                "name": "Network2 · 100 hidden",
                "implementation": "network2",
                "architecture": {
                    "implementation": "network2",
                    "sizes": [784, 100, 10],
                    "layers": [],
                    "activation": "sigmoid",
                    "cost": "cross_entropy",
                    "initialization": "default",
                },
                "note": "A wider single hidden layer. Slower, but a stronger MNIST baseline.",
            },
            {
                "id": "network2-deep",
                "name": "Network2 · 200-100",
                "implementation": "network2",
                "architecture": {
                    "implementation": "network2",
                    "sizes": [784, 200, 100, 10],
                    "layers": [],
                    "activation": "sigmoid",
                    "cost": "cross_entropy",
                    "initialization": "default",
                },
                "note": "Two hidden layers, cross-entropy, sigmoid activations.",
            },
            {
                "id": "network-30",
                "name": "Network · 30 hidden",
                "implementation": "network",
                "architecture": {
                    "implementation": "network",
                    "sizes": [784, 30, 10],
                    "layers": [],
                    "activation": "sigmoid",
                    "cost": "quadratic",
                    "initialization": "default",
                },
                "note": "The original Chapter 1 implementation: quadratic cost, fixed Gaussian initialization.",
            },
            {
                "id": "cnn-basic",
                "name": "CNN · Conv 20x5 + FC 100",
                "implementation": "network3",
                "architecture": {
                    "implementation": "network3",
                    "sizes": [],
                    "activation": "sigmoid",
                    "cost": "cross_entropy",
                    "initialization": "default",
                    "layers": [
                        {"type": "conv", "filters": 20, "in_channels": 1, "filter_size": 5, "pool_size": 2, "activation": "sigmoid", "p_dropout": 0.0},
                        {"type": "fc", "n_in": 20 * 12 * 12, "n_out": 100, "activation": "sigmoid", "p_dropout": 0.0},
                        {"type": "softmax", "n_in": 100, "n_out": 10, "p_dropout": 0.0},
                    ],
                },
                "note": "The book's basic convolutional architecture from conv.py.",
            },
            {
                "id": "cnn-double",
                "name": "CNN · Double conv + FC 100",
                "implementation": "network3",
                "architecture": {
                    "implementation": "network3",
                    "sizes": [],
                    "activation": "relu",
                    "cost": "cross_entropy",
                    "initialization": "default",
                    "layers": [
                        {"type": "conv", "filters": 20, "in_channels": 1, "filter_size": 5, "pool_size": 2, "activation": "relu", "p_dropout": 0.0},
                        {"type": "conv", "filters": 40, "in_channels": 20, "filter_size": 5, "pool_size": 2, "activation": "relu", "p_dropout": 0.0},
                        {"type": "fc", "n_in": 40 * 4 * 4, "n_out": 100, "activation": "relu", "p_dropout": 0.0},
                        {"type": "softmax", "n_in": 100, "n_out": 10, "p_dropout": 0.0},
                    ],
                },
                "note": "The book's double-convolution ReLU architecture. Pure-Python Theano training is slow; start with a subset.",
            },
        ]
    }


@router.get("")
def list_saved() -> dict:
    return {"architectures": db.list_architectures()}


@router.post("")
def save_architecture(payload: ArchitectureSave) -> dict:
    probe = ExperimentCreate(
        name=payload.name,
        architecture=payload.architecture,
        dataset=DatasetConfig(),
        training=TrainingConfig(),
    )
    result = validate_experiment(probe)
    if not result["valid"]:
        raise HTTPException(status_code=422, detail=result)
    saved = db.create_architecture(
        name=payload.name,
        implementation=payload.architecture.implementation,
        config=payload.architecture.model_dump(),
    )
    return {"architecture": saved, "validation": result}


@router.delete("/{architecture_id}")
def delete_saved(architecture_id: str) -> dict:
    if not db.delete_architecture(architecture_id):
        raise HTTPException(status_code=404, detail="Architecture not found")
    return {"deleted": architecture_id}
