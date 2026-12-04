"""End-to-end check: real training through the API, then real inspection.

Runs against a temporary data directory so the developer's .neuralab is untouched.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

E2E_DATA = ROOT / ".runtime" / "e2e-data"
if E2E_DATA.exists():
    shutil.rmtree(E2E_DATA, ignore_errors=True)
E2E_DATA.mkdir(parents=True, exist_ok=True)
os.environ["NEURALAB_DATA_DIR"] = str(E2E_DATA)
os.environ["PYTHONPATH"] = str(ROOT)

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402


def wait_for(client, experiment_id, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/experiments/{experiment_id}")
        experiment = response.json()["experiment"]
        if experiment["status"] in {"completed", "failed", "cancelled"}:
            return experiment
        time.sleep(1)
    raise TimeoutError(f"experiment {experiment_id} did not finish")


def run_experiment(client, payload):
    response = client.post("/api/experiments", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"create failed {response.status_code}: {response.text[:2000]}")
    body = response.json()
    experiment = wait_for(client, body["experiment"]["id"])
    print(
        f"[{payload['architecture']['implementation']}] {experiment['status']} "
        f"epochs={experiment['current_epoch']} model={experiment['model_id']}"
    )
    if experiment["status"] != "completed":
        print("ERROR:", experiment.get("error"))
        raise SystemExit(1)
    assert experiment["metrics"], "no metric rows persisted"
    print("  metric rows:", len(experiment["metrics"]))
    print("  first row:", json.dumps(experiment["metrics"][0]))
    print("  summary:", json.dumps(experiment["summary"]))
    return experiment


def inspect(client, model_id, cnn=False):
    overview = client.get(f"/api/models/{model_id}/overview")
    assert overview.status_code == 200, overview.text[:1000]
    ov = overview.json()["overview"]
    print("  overview params:", ov["parameter_count"], "layers:", len(ov["layers"]))

    if cnn:
        inspection = client.get(f"/api/cnn/inspect/{model_id}?split=test&index=0")
        assert inspection.status_code == 200, inspection.text[:2000]
        ins = inspection.json()["inspection"]
        print("  cnn prediction:", ins["prediction"]["predicted"], "actual:", ins["prediction"]["actual"])
        print("  gradient error:", ins.get("gradient_error"))
        assert ins.get("gradient_error") is None
        for layer in ins["layers"]:
            assert layer.get("weight_gradient_stats") is not None, "missing CNN gradient"
        print("  cnn layers with gradients:", len(ins["layers"]))
    else:
        inspection = client.get(
            f"/api/models/{model_id}/inspect?split=test&index=0&layer=0"
        )
        assert inspection.status_code == 200, inspection.text[:2000]
        ins = inspection.json()["inspection"]
        print("  prediction:", ins["prediction"]["predicted"], "actual:", ins["prediction"]["actual"])
        assert ins["gradients"], "missing gradients"
        assert ins["activations"], "missing activations"
        print("  gradients:", len(ins["gradients"]), "activations:", len(ins["activations"]))

    predict = client.get(f"/api/models/{model_id}/predict?split=test&index=0")
    assert predict.status_code == 200, predict.text[:1000]
    print("  predict ok:", predict.json()["result"]["prediction"]["predicted"])


def main():
    network2_payload = {
        "name": "E2E network2",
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
        "seed": 42,
    }
    cnn_payload = {
        "name": "E2E cnn",
        "architecture": {
            "implementation": "network3",
            "sizes": [],
            "activation": "sigmoid",
            "cost": "cross_entropy",
            "initialization": "default",
            "layers": [
                {"type": "conv", "filters": 2, "in_channels": 1, "filter_size": 5, "pool_size": 2, "activation": "sigmoid", "p_dropout": 0},
                {"type": "fc", "n_in": 2 * 12 * 12, "n_out": 10, "activation": "sigmoid", "p_dropout": 0},
                {"type": "softmax", "n_in": 10, "n_out": 10, "activation": "sigmoid", "p_dropout": 0},
            ],
        },
        "dataset": {"name": "mnist", "train_limit": 200, "validation_limit": 200, "test_limit": 200},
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
        "seed": 42,
    }

    with TestClient(app) as client:
        print("health:", client.get("/api/health").status_code)
        print("dataset summary:", client.get("/api/datasets/mnist/summary").status_code)
        print("samples:", client.get("/api/datasets/mnist/samples?split=test&limit=3").status_code)

        print("\n== feedforward ==")
        experiment = run_experiment(client, network2_payload)
        history = client.get(f"/api/experiments/{experiment['id']}/history")
        print("  history events:", len(history.json()["events"]))
        csv_export = client.get(f"/api/experiments/{experiment['id']}/export?format=csv")
        print("  csv export bytes:", len(csv_export.content))
        inspect(client, experiment["model_id"])

        print("\n== cnn ==")
        cnn_experiment = run_experiment(client, cnn_payload)
        inspect(client, cnn_experiment["model_id"], cnn=True)

        models = client.get("/api/models").json()["models"]
        print("\nmodels:", [(m["implementation"], m["name"]) for m in models])
        print("experiments:", len(client.get("/api/experiments").json()["experiments"]))

        # Static SPA serving from the built frontend.
        root_page = client.get("/")
        assert root_page.status_code == 200
        assert b'id="root"' in root_page.content
        spa_route = client.get("/playground")
        assert spa_route.status_code == 200 and b'id="root"' in spa_route.content
        asset_match = re.search(rb'/assets/([^"\']+\.js)', root_page.content)
        assert asset_match, "built JS bundle not referenced by index.html"
        asset = client.get("/assets/" + asset_match.group(1).decode())
        assert asset.status_code == 200
        print("static serving OK:", len(asset.content), "bytes")

    print("\nE2E OK")


if __name__ == "__main__":
    main()
