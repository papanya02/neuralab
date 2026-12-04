"""Unit tests for architecture validation and dimension resolution.

These tests are pure Python 3 metadata logic: they never execute a Legacy
worker, so they are fast and always run.
"""
from __future__ import annotations

import pytest

from backend.app.schemas import (
    ArchitectureConfig,
    DatasetConfig,
    ExperimentCreate,
    LayerConfig,
    TrainingConfig,
)
from backend.app.validation import validate_experiment


def make_config(architecture: ArchitectureConfig, **training) -> ExperimentCreate:
    return ExperimentCreate(
        name="validation test",
        architecture=architecture,
        dataset=DatasetConfig(train_limit=200, validation_limit=100, test_limit=100),
        training=TrainingConfig(**training),
        seed=1,
    )


def test_valid_network2_architecture() -> None:
    result = validate_experiment(make_config(ArchitectureConfig(sizes=[784, 30, 10])))
    assert result["valid"] is True
    assert result["resolved"]["kind"] == "feedforward"
    assert result["resolved"]["parameter_count"] == 784 * 30 + 30 + 30 * 10 + 10
    assert result["resolved"]["activation"] == "sigmoid"


def test_network_implementation_forces_quadratic_cost() -> None:
    result = validate_experiment(
        make_config(
            ArchitectureConfig(implementation="network", sizes=[784, 10], cost="cross_entropy")
        )
    )
    assert result["valid"] is True
    assert result["resolved"]["cost"] == "quadratic"
    assert any("quadratic" in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    "sizes",
    [
        [784, 10, 5],  # output must be 10
        [100, 10],  # input must be 784
        [784],  # too few layers
    ],
)
def test_invalid_feedforward_sizes(sizes: list[int]) -> None:
    result = validate_experiment(make_config(ArchitectureConfig(sizes=sizes)))
    assert result["valid"] is False
    assert result["errors"]


def test_mini_batch_larger_than_training_split() -> None:
    result = validate_experiment(
        make_config(ArchitectureConfig(sizes=[784, 10]), mini_batch_size=500)
    )
    assert result["valid"] is False
    assert any("mini-batch" in error for error in result["errors"])


def cnn_architecture() -> ArchitectureConfig:
    return ArchitectureConfig(
        implementation="network3",
        layers=[
            LayerConfig(
                type="conv",
                filters=4,
                in_channels=1,
                filter_size=5,
                pool_size=2,
                activation="sigmoid",
            ),
            LayerConfig(type="fc", n_in=4 * 12 * 12, n_out=10, activation="sigmoid"),
            LayerConfig(type="softmax", n_in=10, n_out=10),
        ],
    )


def test_valid_cnn_architecture() -> None:
    result = validate_experiment(make_config(cnn_architecture()))
    assert result["valid"] is True
    resolved = result["resolved"]
    assert resolved["kind"] == "cnn"
    assert resolved["layers"][0]["output_shape"] == [4, 12, 12]
    assert resolved["metrics_available"]["training_cost"] is False
    assert resolved["metrics_available"]["evaluation_accuracy"] is True
    expected = (4 * 1 * 5 * 5 + 4) + (4 * 12 * 12 * 10 + 10) + (10 * 10 + 10)
    assert resolved["parameter_count"] == expected


def test_cnn_requires_softmax_last() -> None:
    architecture = cnn_architecture()
    architecture.layers = architecture.layers[:-1]
    result = validate_experiment(make_config(architecture))
    assert result["valid"] is False
    assert any("SoftmaxLayer" in error for error in result["errors"])


def test_cnn_fc_dimension_mismatch() -> None:
    architecture = cnn_architecture()
    architecture.layers[1].n_in = 999
    result = validate_experiment(make_config(architecture))
    assert result["valid"] is False
    assert any("flattens to" in error for error in result["errors"])


def test_cnn_warns_about_missing_training_loss() -> None:
    result = validate_experiment(make_config(cnn_architecture()))
    assert any("training loss" in warning for warning in result["warnings"])


def test_cnn_conv_output_cannot_be_empty() -> None:
    architecture = ArchitectureConfig(
        implementation="network3",
        layers=[
            LayerConfig(
                type="conv",
                filters=2,
                in_channels=1,
                filter_size=29,
                pool_size=2,
            ),
            LayerConfig(type="softmax", n_in=1, n_out=10),
        ],
    )
    result = validate_experiment(make_config(architecture))
    assert result["valid"] is False
