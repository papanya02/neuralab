"""Python 2.7 probe used by the numerical compatibility tests.

This script is executed with the native Python 2.7 interpreter, not imported by
the Python 3 test process. It imports the original modules and reports the raw
results as one JSON object on stdout. Original ``print`` output goes to stderr so
the JSON stream stays clean.

Usage (from the repository root):
    .runtime\\python27\\python.exe backend\\tests\\legacy_probe.py <action> [args]
"""
from __future__ import print_function

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.chdir(SRC)

PROTO = sys.stdout
sys.stdout = sys.stderr

import numpy as np

import mnist_loader


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return dict((k, _json(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value


def _emit(payload):
    PROTO.write(json.dumps(_json(payload)) + "\n")
    PROTO.flush()


def _data():
    return mnist_loader.load_data_wrapper()


def _vectorized(label):
    result = np.zeros((10, 1))
    result[int(label)] = 1.0
    return result


def _feedforward_result(net, x, y, implementation):
    output = np.asarray(net.feedforward(x)).reshape(-1)
    # The original backprop methods expect a one-hot column vector. Validation
    # and test splits store integer labels, so convert before calling backprop.
    y_vec = y if isinstance(y, np.ndarray) else _vectorized(y)
    nabla_b, nabla_w = net.backprop(x, y_vec)
    return {
        "implementation": implementation,
        "predicted": int(np.argmax(output)),
        "output": output.tolist(),
        "grad_w0": np.asarray(nabla_w[0]).reshape(-1).tolist(),
        "grad_b0": np.asarray(nabla_b[0]).reshape(-1).tolist(),
        "sizes": [int(n) for n in net.sizes],
    }


def train_network2(artifact_path):
    import network2

    np.random.seed(1234)
    training, validation, test = _data()
    net = network2.Network([784, 20, 10], cost=network2.CrossEntropyCost)
    net.SGD(
        training[:120],
        1,
        10,
        0.5,
        lmbda=0.0,
        evaluation_data=validation[:120],
        monitor_evaluation_cost=False,
        monitor_evaluation_accuracy=False,
        monitor_training_cost=False,
        monitor_training_accuracy=False,
    )
    net.save(artifact_path)
    x, y = test[0]
    _emit(_feedforward_result(net, x, y, "network2"))


def train_network(artifact_path):
    import network

    np.random.seed(4321)
    training, validation, test = _data()
    net = network.Network([784, 20, 10])
    net.SGD(training[:120], 1, 10, 0.5, test_data=None)
    payload = {
        "implementation": "network",
        "sizes": [int(n) for n in net.sizes],
        "weights": [w.tolist() for w in net.weights],
        "biases": [b.tolist() for b in net.biases],
        "cost": "QuadraticCost",
    }
    with open(artifact_path, "w") as handle:
        json.dump(payload, handle)
    x, y = test[0]
    _emit(_feedforward_result(net, x, y, "network"))


def forward_network2(artifact_path, split, index):
    import network2

    net = network2.load(artifact_path)
    training, validation, test = _data()
    x, y = {"training": training, "validation": validation, "test": test}[split][index]
    _emit(_feedforward_result(net, x, y, "network2"))


def cnn_artifact(artifact_path, split, index):
    import theano
    import network3

    np.random.seed(2024)
    layers = [
        network3.ConvPoolLayer(
            filter_shape=(4, 1, 5, 5), image_shape=(1, 1, 28, 28), poolsize=(2, 2)
        ),
        network3.FullyConnectedLayer(n_in=4 * 12 * 12, n_out=10),
        network3.SoftmaxLayer(n_in=10, n_out=10),
    ]
    net = network3.Network(layers, 1)

    architecture = {
        "implementation": "network3",
        "layers": [
            {
                "type": "conv",
                "filters": 4,
                "in_channels": 1,
                "filter_size": 5,
                "pool_size": 2,
                "activation": "sigmoid",
                "input_shape": [1, 28, 28],
                "output_shape": [4, 12, 12],
            },
            {
                "type": "fc",
                "n_in": 4 * 12 * 12,
                "n_out": 10,
                "activation": "sigmoid",
                "p_dropout": 0.0,
                "input_shape": [4, 12, 12],
                "output_shape": [1, 1, 10],
            },
            {
                "type": "softmax",
                "n_in": 10,
                "n_out": 10,
                "p_dropout": 0.0,
                "input_shape": [1, 1, 10],
                "output_shape": [1, 1, 10],
            },
        ],
    }
    params = [
        {"w": layer.w.get_value().tolist(), "b": layer.b.get_value().tolist()}
        for layer in layers
    ]
    artifact = {
        "implementation": "network3",
        "architecture": architecture,
        "params": params,
        "training": {"epochs": 0, "mini_batch_size": 1, "eta": 0.0, "lmbda": 0.0},
        "metrics": [],
        "seed": 2024,
    }
    with open(artifact_path, "w") as handle:
        json.dump(artifact, handle)

    training, validation, test = _data()
    x, y = {"training": training, "validation": validation, "test": test}[split][index]
    x = np.asarray(x, dtype=theano.config.floatX).reshape(1, 784)
    probs = theano.function([net.x], net.layers[-1].output)(x)[0]
    cost = net.layers[-1].cost(net)
    grads = theano.grad(cost, net.params)
    grad_values = theano.function([net.x, net.y], grads)(x, np.asarray([y], dtype="int32"))
    _emit(
        {
            "implementation": "network3",
            "predicted": int(np.argmax(probs)),
            "probabilities": probs.tolist(),
            "grad_shapes": [list(np.asarray(g).shape) for g in grad_values],
        }
    )


def main():
    if len(sys.argv) < 2:
        _emit({"error": "missing action"})
        return 1
    action = sys.argv[1]
    try:
        if action == "train_network2":
            train_network2(sys.argv[2])
        elif action == "train_network":
            train_network(sys.argv[2])
        elif action == "forward_network2":
            forward_network2(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        elif action == "cnn_artifact":
            cnn_artifact(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        else:
            _emit({"error": "unknown action: %s" % action})
            return 1
    except Exception as exc:  # noqa: BLE001 - probe must report, not crash
        import traceback

        _emit({"error": str(exc), "traceback": traceback.format_exc()})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
