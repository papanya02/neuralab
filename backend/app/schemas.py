"""Pydantic request/response schemas shared by the API routers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Implementation = Literal["network", "network2", "network3"]
Activation = Literal["sigmoid", "tanh", "relu"]
CostName = Literal["cross_entropy", "quadratic"]
Initialization = Literal["default", "large"]
LayerType = Literal["conv", "fc", "softmax"]


class LayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LayerType
    # Convolutional / pooling parameters (network3 ConvPoolLayer).
    filters: int | None = None
    in_channels: int | None = None
    filter_size: int | None = None
    pool_size: int | None = None
    # Fully connected / softmax parameters.
    n_in: int | None = None
    n_out: int | None = None
    activation: Activation = "sigmoid"
    p_dropout: float = Field(default=0.0, ge=0.0, le=1.0)


class ArchitectureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    implementation: Implementation = "network2"
    sizes: list[int] = Field(default_factory=lambda: [784, 30, 10])
    layers: list[LayerConfig] = Field(default_factory=list)
    activation: Activation = "sigmoid"
    cost: CostName = "cross_entropy"
    initialization: Initialization = "default"


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["mnist"] = "mnist"
    train_limit: int | None = 5000
    validation_limit: int | None = 1000
    test_limit: int | None = 1000


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=3, ge=1, le=200)
    mini_batch_size: int = Field(default=10, ge=1, le=1000)
    eta: float = Field(default=0.1, gt=0.0, le=10.0)
    lmbda: float = Field(default=0.0, ge=0.0)
    monitor_training_cost: bool = True
    monitor_training_accuracy: bool = True
    monitor_evaluation_cost: bool = True
    monitor_evaluation_accuracy: bool = True
    checkpoint_every: int = Field(default=0, ge=0, le=100)


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Untitled experiment", min_length=1, max_length=120)
    architecture: ArchitectureConfig
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str]
    warnings: list[str]
    resolved: dict


class ArchitectureSave(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    architecture: ArchitectureConfig


class PredictRequest(BaseModel):
    split: Literal["training", "validation", "test"] = "test"
    index: int = Field(default=0, ge=0)
    layer: int | None = Field(default=None, ge=0)
    include_values: bool = True


class CnnInspectRequest(BaseModel):
    split: Literal["training", "validation", "test"] = "test"
    index: int = Field(default=0, ge=0)


class ImportModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    implementation: Implementation
    architecture: ArchitectureConfig
    artifact: dict
    metadata: dict = Field(default_factory=dict)
