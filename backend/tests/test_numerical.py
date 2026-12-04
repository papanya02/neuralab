"""Numerical compatibility tests.

These tests execute the ORIGINAL Python 2.7 modules directly (via
``legacy_probe.py``) and compare their raw outputs with what the adapter returns
for the same artifact and sample. If the adapter ever silently re-implemented a
computation, these comparisons would fail.
"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from backend.app.legacy_service import get_service


def run_probe(python27, probe_path, legacy_env, *args: str) -> dict:
    completed = subprocess.run(
        [python27, str(probe_path), *args],
        cwd=str(probe_path.parents[2]),
        env=legacy_env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise AssertionError(
            "Legacy probe produced no JSON.\n"
            f"exit={completed.returncode}\nstdout={completed.stdout}\nstderr={completed.stderr[-4000:]}"
        )
    payload = json.loads(lines[-1])
    if "error" in payload:
        raise AssertionError(f"Legacy probe error: {payload['error']}\n{payload.get('traceback', '')}")
    return payload


def model_dict(artifact_path, implementation: str, sizes: list[int] | None = None) -> dict:
    architecture = {"implementation": implementation, "layers": []}
    if sizes is not None:
        architecture["sizes"] = sizes
    return {
        "model_id": "probe",
        "artifact_path": str(artifact_path),
        "implementation": implementation,
        "architecture": architecture,
        "metadata": {},
    }


def test_network2_prediction_and_gradients_match_original(
    python27, probe_path, legacy_env, tmp_path
) -> None:
    artifact_path = tmp_path / "network2_probe.json"

    reference = run_probe(python27, probe_path, legacy_env, "train_network2", str(artifact_path))
    model = model_dict(artifact_path, "network2", reference["sizes"])

    service = get_service()
    prediction = service.predict(model, split="test", index=0)["prediction"]
    assert prediction["predicted"] == reference["predicted"]
    assert prediction["output"] == pytest.approx(reference["output"], rel=1e-6, abs=1e-6)

    inspection = service.inspect_model(
        model,
        split="test",
        index=0,
        layer=0,
        include_values=True,
        include_gradients=True,
        include_activations=True,
    )
    assert inspection["prediction"]["predicted"] == reference["predicted"]

    gradient_layer = inspection["gradients"][0]
    flat_weight_gradient = [
        value for row in gradient_layer["weight_gradients"] for value in row
    ]
    assert flat_weight_gradient == pytest.approx(reference["grad_w0"], rel=1e-5, abs=1e-6)
    flat_bias_gradient = [row[0] for row in gradient_layer["bias_gradients"]]
    assert flat_bias_gradient == pytest.approx(reference["grad_b0"], rel=1e-5, abs=1e-6)

    # The activation trace is recorded from the original feedforward.
    assert [activation["shape"] for activation in inspection["activations"]] == [
        [784],
        [20],
        [10],
    ]


def test_network_prediction_and_gradients_match_original(
    python27, probe_path, legacy_env, tmp_path
) -> None:
    artifact_path = tmp_path / "network_probe.json"

    reference = run_probe(python27, probe_path, legacy_env, "train_network", str(artifact_path))
    model = model_dict(artifact_path, "network", reference["sizes"])

    service = get_service()
    prediction = service.predict(model, split="test", index=0)["prediction"]
    assert prediction["predicted"] == reference["predicted"]
    assert prediction["output"] == pytest.approx(reference["output"], rel=1e-6, abs=1e-6)

    inspection = service.inspect_model(
        model,
        split="test",
        index=0,
        layer=0,
        include_values=True,
        include_gradients=True,
        include_activations=False,
    )
    gradient_layer = inspection["gradients"][0]
    flat_weight_gradient = [
        value for row in gradient_layer["weight_gradients"] for value in row
    ]
    assert flat_weight_gradient == pytest.approx(reference["grad_w0"], rel=1e-5, abs=1e-6)


@pytest.mark.skipif(
    os.environ.get("NEURALAB_SLOW_TESTS") != "1",
    reason="CNN graph compilation is slow; set NEURALAB_SLOW_TESTS=1 to run.",
)
def test_cnn_forward_matches_original(python27, probe_path, legacy_env, tmp_path) -> None:
    artifact_path = tmp_path / "cnn_probe.json"

    reference = run_probe(python27, probe_path, legacy_env, "cnn_artifact", str(artifact_path), "test", "0")
    model = {
        "model_id": "probe-cnn",
        "artifact_path": str(artifact_path),
        "implementation": "network3",
        "architecture": {},
        "metadata": {},
    }

    service = get_service()
    inspection = service.inspect_model(model, split="test", index=0)
    assert inspection["prediction"]["predicted"] == reference["predicted"]
    assert inspection["prediction"]["probabilities"] == pytest.approx(
        reference["probabilities"], rel=1e-5, abs=1e-6
    )
    assert inspection["gradient_error"] is None
    for layer in inspection["layers"]:
        assert layer.get("weight_gradient_stats") is not None
