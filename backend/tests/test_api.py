"""API smoke tests.

These exercise the FastAPI surface without starting a training run. Tests that
need the native Python 2.7 runtime use the ``python27`` fixture and are skipped
when it is absent.
"""
from __future__ import annotations


def test_health(client, python27) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["runtime"]["python27_available"] is True


def test_system(client) -> None:
    response = client.get("/api/system")
    assert response.status_code == 200
    body = response.json()
    names = {module["name"] for module in body["legacy_modules"]}
    assert {"network.py", "network2.py", "network3.py", "mnist_loader.py"} <= names


def test_dataset_catalog(client) -> None:
    response = client.get("/api/datasets")
    assert response.status_code == 200
    datasets = response.json()["datasets"]
    assert datasets[0]["name"] == "mnist"
    assert datasets[0]["input_dim"] == 784


def test_presets(client) -> None:
    response = client.get("/api/architectures/presets")
    assert response.status_code == 200
    presets = response.json()["presets"]
    assert presets
    implementations = {preset["implementation"] for preset in presets}
    assert {"network", "network2", "network3"} <= implementations


def test_validate_endpoint(client) -> None:
    payload = {
        "name": "api validation",
        "architecture": {
            "implementation": "network2",
            "sizes": [784, 30, 10],
            "layers": [],
            "activation": "sigmoid",
            "cost": "cross_entropy",
            "initialization": "default",
        },
        "dataset": {"name": "mnist", "train_limit": 200, "validation_limit": 100, "test_limit": 100},
        "training": {
            "epochs": 1,
            "mini_batch_size": 10,
            "eta": 0.5,
            "lmbda": 0.0,
            "monitor_training_cost": True,
            "monitor_training_accuracy": True,
            "monitor_evaluation_cost": True,
            "monitor_evaluation_accuracy": True,
            "checkpoint_every": 0,
        },
        "seed": 7,
    }
    response = client.post("/api/architectures/validate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["resolved"]["parameter_count"] == 784 * 30 + 30 + 30 * 10 + 10


def test_validate_rejects_bad_architecture(client) -> None:
    payload = {
        "name": "bad",
        "architecture": {
            "implementation": "network",
            "sizes": [784, 7],
            "layers": [],
            "activation": "sigmoid",
            "cost": "quadratic",
            "initialization": "default",
        },
        "dataset": {"name": "mnist", "train_limit": 200, "validation_limit": 100, "test_limit": 100},
        "training": {"epochs": 1, "mini_batch_size": 10, "eta": 0.5, "lmbda": 0.0},
        "seed": 1,
    }
    response = client.post("/api/architectures/validate", json=payload)
    assert response.status_code == 200
    assert response.json()["valid"] is False


def test_saved_architecture_crud(client) -> None:
    architecture = {
        "implementation": "network2",
        "sizes": [784, 16, 10],
        "layers": [],
        "activation": "sigmoid",
        "cost": "cross_entropy",
        "initialization": "default",
    }
    created = client.post(
        "/api/architectures", json={"name": "test architecture", "architecture": architecture}
    )
    assert created.status_code in (200, 201)
    architecture_id = created.json()["architecture"]["id"]

    listed = client.get("/api/architectures")
    assert listed.status_code == 200
    assert any(item["id"] == architecture_id for item in listed.json()["architectures"])

    deleted = client.delete(f"/api/architectures/{architecture_id}")
    assert deleted.status_code == 200


def test_models_listing_and_missing_model(client) -> None:
    listed = client.get("/api/models")
    assert listed.status_code == 200
    assert isinstance(listed.json()["models"], list)

    missing = client.get("/api/models/mdl_does_not_exist")
    assert missing.status_code == 404


def test_experiments_listing(client) -> None:
    response = client.get("/api/experiments")
    assert response.status_code == 200
    assert isinstance(response.json()["experiments"], list)


def test_legacy_status_handshake(client, python27) -> None:
    response = client.get("/api/legacy/status")
    assert response.status_code == 200
    body = response.json()
    assert body["service_available"] is True
    assert body["service"]["python"].startswith("2.7")
    assert body["modules"]["network2"]["available"] is True


def test_mnist_summary_through_original_loader(client, python27) -> None:
    response = client.get("/api/datasets/mnist/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["splits"]["training"]["count"] == 50000
    assert body["splits"]["test"]["input_dim"] == 784
    assert body["classes"] == 10
