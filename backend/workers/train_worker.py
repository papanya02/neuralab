"""Neural Lab Legacy training worker (runs under Python 2.7).

This worker calls the ORIGINAL implementations:
  * ``network.Network.update_mini_batch`` / ``feedforward`` / ``backprop``
  * ``network2.Network.update_mini_batch`` / ``total_cost`` / ``accuracy``
  * ``network3.Network.SGD``

The orchestration loop only decides when to call those original methods and
when to sample metrics. It does not implement gradients, updates, convolution,
pooling, dropout or softmax.
"""
from __future__ import print_function

import json
import os
import random
import re
import sys
import time
import traceback
from datetime import datetime

PROTO = sys.stdout
STDERR = sys.stderr
sys.stdout = STDERR

ROOT = os.environ.get("NEURALAB_RESOURCE_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.chdir(SRC)

import numpy as np
import network
import network2
import mnist_loader


def emit(payload):
    PROTO.write(json.dumps(payload, ensure_ascii=False) + "\n")
    PROTO.flush()


def log(message):
    emit({"type": "log", "message": message})


def to_py(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return dict((k, to_py(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    return value


def clean(value):
    """Replace NaN/inf with None so the payload is strict JSON."""
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, np.floating):
        return clean(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value.tolist()]
    if isinstance(value, dict):
        return dict((k, clean(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def now():
    return datetime.utcnow().isoformat() + "Z"


def resolve_count(limit, total):
    return total if limit is None else min(int(limit), total)


def network_parameter_count(sizes):
    return int(sum(n_out * n_in + n_out for n_in, n_out in zip(sizes[:-1], sizes[1:])))


def save_network_artifact(net, implementation, path, meta_path, config, metrics, summary):
    if implementation == "network2":
        net.save(path)
    else:
        data = {
            "implementation": "network",
            "sizes": [int(n) for n in net.sizes],
            "weights": [w.tolist() for w in net.weights],
            "biases": [b.tolist() for b in net.biases],
            "cost": "QuadraticCost",
        }
        with open(path, "w") as handle:
            json.dump(data, handle)
    meta = {
        "created_at": now(),
        "implementation": implementation,
        "architecture": config["architecture"],
        "dataset": config["dataset"],
        "training": config["training"],
        "seed": config["seed"],
        "metrics": metrics,
        "summary": summary,
        "legacy_source": "src/network2.py" if implementation == "network2" else "src/network.py",
        "format": "network2-json" if implementation == "network2" else "neuralab-network-json",
    }
    with open(meta_path, "w") as handle:
        json.dump(meta, handle)
    return meta


def train_feedforward(config):
    implementation = config["architecture"]["implementation"]
    sizes = [int(n) for n in config["architecture"]["sizes"]]
    training = config["training"]
    dataset = config["dataset"]
    seed = int(config["seed"])
    epochs = int(training["epochs"])
    batch_size = int(training["mini_batch_size"])
    eta = float(training["eta"])
    lmbda = float(training.get("lmbda", 0.0))

    random.seed(seed)
    np.random.seed(seed)

    log("Loading MNIST through the original mnist_loader.load_data_wrapper()")
    tr, va, te = mnist_loader.load_data_wrapper()
    train = list(tr[:resolve_count(dataset.get("train_limit"), len(tr))])
    validation = list(va[:resolve_count(dataset.get("validation_limit"), len(va))])
    test = list(te[:resolve_count(dataset.get("test_limit"), len(te))])
    log("Data ready: %d train / %d validation / %d test" % (len(train), len(validation), len(test)))

    if implementation == "network":
        net = network.Network(sizes)
        cost_name = "QuadraticCost"
        initialization = "network.py Gaussian"
    else:
        cost_name = config["architecture"].get("cost", "cross_entropy")
        cost_cls = network2.CrossEntropyCost if cost_name == "cross_entropy" else network2.QuadraticCost
        net = network2.Network(sizes, cost=cost_cls)
        initialization = config["architecture"].get("initialization", "default")
        if initialization == "large":
            net.large_weight_initializer()
        cost_name = cost_cls.__name__

    emit({
        "type": "meta",
        "implementation": implementation,
        "architecture": config["architecture"],
        "resolved": config.get("resolved"),
        "dataset": {
            "name": "mnist",
            "training": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "seed": seed,
        "parameter_count": network_parameter_count(sizes),
        "cost": cost_name,
        "initialization": initialization,
        "activation": "sigmoid",
        "metrics_available": {
            "training_cost": True,
            "training_accuracy": True,
            "evaluation_cost": True,
            "evaluation_accuracy": True,
            "test_accuracy": True,
        },
    })

    metrics_history = []
    total_start = time.time()
    n_train = len(train)

    for epoch in range(epochs):
        epoch_start = time.time()
        random.shuffle(train)
        mini_batches = [train[k:k + batch_size] for k in range(0, n_train, batch_size)]
        for mini_batch in mini_batches:
            if implementation == "network":
                net.update_mini_batch(mini_batch, eta)
            else:
                net.update_mini_batch(mini_batch, eta, lmbda, n_train)
        duration = time.time() - epoch_start

        metrics = {"epoch": epoch + 1, "duration": duration}
        if implementation == "network2":
            if training.get("monitor_training_cost", True):
                metrics["training_cost"] = float(net.total_cost(train, lmbda, convert=False))
            if training.get("monitor_training_accuracy", True):
                metrics["training_accuracy"] = float(net.accuracy(train, convert=True)) / float(n_train)
            if training.get("monitor_evaluation_cost", True):
                metrics["evaluation_cost"] = float(net.total_cost(validation, lmbda, convert=True))
            if training.get("monitor_evaluation_accuracy", True):
                metrics["evaluation_accuracy"] = float(net.accuracy(validation)) / float(len(validation))
        else:
            if training.get("monitor_training_cost", True):
                total_cost = 0.0
                for x, y in train:
                    a = net.feedforward(x)
                    total_cost += 0.5 * np.linalg.norm(a - y) ** 2
                metrics["training_cost"] = float(total_cost / n_train)
                metrics["training_cost_source"] = "derived quadratic cost (network.py has no cost monitor)"
            if training.get("monitor_training_accuracy", True):
                correct = 0
                for x, y in train:
                    if int(np.argmax(net.feedforward(x))) == int(np.argmax(y)):
                        correct += 1
                metrics["training_accuracy"] = float(correct) / float(n_train)
            if training.get("monitor_evaluation_cost", True):
                total_cost = 0.0
                for x, y in validation:
                    a = net.feedforward(x)
                    total_cost += 0.5 * np.linalg.norm(a - mnist_loader.vectorized_result(int(y))) ** 2
                metrics["evaluation_cost"] = float(total_cost / len(validation))
                metrics["evaluation_cost_source"] = "derived quadratic cost (network.py has no cost monitor)"
            if training.get("monitor_evaluation_accuracy", True):
                metrics["evaluation_accuracy"] = float(net.evaluate(validation)) / float(len(validation))

        metrics = clean(metrics)
        metrics_history.append(metrics)
        emit({
            "type": "epoch",
            "epoch": epoch + 1,
            "total_epochs": epochs,
            "progress": float(epoch + 1) / float(epochs),
            "metrics": metrics,
        })

        checkpoint_every = int(training.get("checkpoint_every", 0))
        if checkpoint_every and (epoch + 1) % checkpoint_every == 0 and (epoch + 1) < epochs:
            checkpoint_path = config["checkpoint_path_template"] % (epoch + 1)
            checkpoint_meta = checkpoint_path + ".meta.json"
            save_network_artifact(net, implementation, checkpoint_path, checkpoint_meta, config, metrics_history, {
                "epoch": epoch + 1,
                "checkpoint": True,
            })
            emit({
                "type": "checkpoint",
                "epoch": epoch + 1,
                "artifact_path": checkpoint_path,
                "meta_path": checkpoint_meta,
                "metrics": metrics,
            })

    if implementation == "network2":
        test_correct = int(net.accuracy(test))
    else:
        test_correct = int(net.evaluate(test))
    test_accuracy = float(test_correct) / float(len(test))
    summary = {
        "test_accuracy": test_accuracy,
        "test_correct": test_correct,
        "test_total": len(test),
        "epochs": epochs,
        "duration": time.time() - total_start,
        "final_epoch_metrics": metrics_history[-1] if metrics_history else {},
    }
    meta = save_network_artifact(net, implementation, config["artifact_path"], config["meta_path"], config, metrics_history, summary)
    emit({
        "type": "done",
        "summary": clean(summary),
        "metrics": metrics_history,
        "artifact_path": config["artifact_path"],
        "meta_path": config["meta_path"],
        "meta": clean(meta),
    })


# ---------------------------------------------------------------------------
# network3 training
# ---------------------------------------------------------------------------

class LineParser(object):
    """Forward original network3 print output to stderr and parse metrics."""

    def __init__(self):
        self.buffer = ""
        self.current_epoch = 0
        self.last_test_accuracy = None
        self.epoch_metrics = []

    def write(self, text):
        STDERR.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.line(line)

    def flush(self):
        STDERR.flush()

    def line(self, line):
        stripped = line.strip()
        if not stripped:
            return
        match = re.search(r"Epoch (\d+): validation accuracy ([\d.]+)%", stripped)
        if match:
            self.current_epoch = int(match.group(1)) + 1
            accuracy = float(match.group(2)) / 100.0
            metrics = {"epoch": self.current_epoch, "evaluation_accuracy": accuracy}
            if self.last_test_accuracy is not None:
                metrics["test_accuracy"] = self.last_test_accuracy
            self.epoch_metrics.append(metrics)
            emit({
                "type": "epoch",
                "epoch": self.current_epoch,
                "metrics": metrics,
                "raw": stripped,
            })
            return
        match = re.search(r"The corresponding test accuracy is ([\d.]+)%", stripped)
        if match:
            self.last_test_accuracy = float(match.group(1)) / 100.0
            emit({"type": "metric", "name": "test_accuracy", "value": self.last_test_accuracy, "epoch": self.current_epoch, "raw": stripped})
            return
        match = re.search(r"Training mini-batch number (\d+)", stripped)
        if match:
            emit({"type": "progress", "iteration": int(match.group(1)), "raw": stripped})
            return
        match = re.search(r"Best validation accuracy of ([\d.]+)% obtained at iteration (\d+)", stripped)
        if match:
            emit({"type": "metric", "name": "best_validation_accuracy", "value": float(match.group(1)) / 100.0, "iteration": int(match.group(2)), "raw": stripped})
            return
        match = re.search(r"Corresponding test accuracy of ([\d.]+)%", stripped)
        if match:
            self.last_test_accuracy = float(match.group(1)) / 100.0
            emit({"type": "metric", "name": "final_test_accuracy", "value": self.last_test_accuracy, "raw": stripped})
            return
        emit({"type": "log", "message": stripped})


def build_cnn_layers(config):
    import theano
    import network3
    architecture = config["architecture"]
    resolved = config.get("resolved") or {}
    resolved_layers = resolved.get("layers") or []
    batch_size = int(config["training"]["mini_batch_size"])

    def activation(name):
        if name == "tanh":
            return network3.tanh
        if name == "relu":
            return network3.ReLU
        return network3.sigmoid

    layers = []
    for index, layer_config in enumerate(architecture["layers"]):
        layer_type = layer_config["type"]
        shape = resolved_layers[index] if index < len(resolved_layers) else {}
        if layer_type == "conv":
            input_shape = shape.get("input_shape") or [1, 28, 28]
            channels, height, width = int(input_shape[0]), int(input_shape[1]), int(input_shape[2])
            layer = network3.ConvPoolLayer(
                image_shape=(batch_size, channels, height, width),
                filter_shape=(int(layer_config["filters"]), int(layer_config["in_channels"]),
                              int(layer_config["filter_size"]), int(layer_config["filter_size"])),
                poolsize=(int(layer_config["pool_size"]), int(layer_config["pool_size"])),
                activation_fn=activation(layer_config.get("activation", "sigmoid")),
            )
        elif layer_type == "fc":
            layer = network3.FullyConnectedLayer(
                n_in=int(layer_config["n_in"]),
                n_out=int(layer_config["n_out"]),
                activation_fn=activation(layer_config.get("activation", "sigmoid")),
                p_dropout=float(layer_config.get("p_dropout", 0.0)),
            )
        else:
            layer = network3.SoftmaxLayer(
                n_in=int(layer_config["n_in"]),
                n_out=int(layer_config["n_out"]),
                p_dropout=float(layer_config.get("p_dropout", 0.0)),
            )
        layers.append(layer)
    return layers, batch_size


def train_cnn(config):
    import theano
    import theano.tensor as T
    import network3

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    training = config["training"]
    dataset = config["dataset"]
    epochs = int(training["epochs"])
    batch_size = int(training["mini_batch_size"])
    eta = float(training["eta"])
    lmbda = float(training.get("lmbda", 0.0))

    layers, batch_size = build_cnn_layers(config)
    net = network3.Network(layers, batch_size)
    parameter_count = int(sum(np.asarray(layer.w.get_value()).size + np.asarray(layer.b.get_value()).size for layer in layers))

    emit({
        "type": "meta",
        "implementation": "network3",
        "architecture": config["architecture"],
        "resolved": config.get("resolved"),
        "dataset": {
            "name": "mnist",
            "training": dataset.get("train_limit"),
            "validation": dataset.get("validation_limit"),
            "test": dataset.get("test_limit"),
        },
        "seed": seed,
        "parameter_count": parameter_count,
        "activation": "mixed",
        "metrics_available": {
            "training_cost": False,
            "training_accuracy": False,
            "evaluation_cost": False,
            "evaluation_accuracy": True,
            "test_accuracy": True,
        },
    })

    log("Loading MNIST through the original mnist_loader.load_data()")
    tr_d, va_d, te_d = mnist_loader.load_data()
    train_limit = resolve_count(dataset.get("train_limit"), len(tr_d[0]))
    val_limit = resolve_count(dataset.get("validation_limit"), len(va_d[0]))
    test_limit = resolve_count(dataset.get("test_limit"), len(te_d[0]))

    if dataset.get("train_limit") is None and dataset.get("validation_limit") is None and dataset.get("test_limit") is None:
        log("Using the original network3.load_data_shared() for full MNIST")
        training_data, validation_data, test_data = network3.load_data_shared()
    else:
        def shared_subset(data, count):
            xs = theano.shared(np.asarray(data[0][:count], dtype=theano.config.floatX), borrow=True)
            ys = theano.shared(np.asarray(data[1][:count], dtype=theano.config.floatX), borrow=True)
            return xs, T.cast(ys, "int32")
        training_data = shared_subset(tr_d, train_limit)
        validation_data = shared_subset(va_d, val_limit)
        test_data = shared_subset(te_d, test_limit)
    log("Data ready: %d train / %d validation / %d test" % (train_limit, val_limit, test_limit))

    parser = LineParser()
    original_stdout = sys.stdout
    sys.stdout = parser
    started = time.time()
    try:
        net.SGD(training_data, epochs, batch_size, eta, validation_data, test_data, lmbda=lmbda)
    finally:
        sys.stdout = original_stdout
        parser.flush()

    metrics_history = parser.epoch_metrics
    final_test = parser.last_test_accuracy
    if final_test is None:
        # network3 prints the corresponding test accuracy only when validation
        # improves. If it never printed, leave the value unavailable.
        final_test = None
    summary = {
        "test_accuracy": final_test,
        "epochs": epochs,
        "duration": time.time() - started,
        "final_epoch_metrics": metrics_history[-1] if metrics_history else {},
        "note": "network3.SGD reports validation and test accuracy; it does not expose per-epoch training loss.",
    }

    params = []
    for layer in layers:
        params.append({
            "w": to_py(np.asarray(layer.w.get_value())),
            "b": to_py(np.asarray(layer.b.get_value())),
        })
    architecture = {
        "layers": config.get("resolved", {}).get("layers", []),
        "input_shape": config.get("resolved", {}).get("input_shape", [1, 28, 28]),
        "activation": config["architecture"].get("activation", "sigmoid"),
    }
    artifact = {
        "implementation": "network3",
        "created_at": now(),
        "architecture": architecture,
        "params": params,
        "training": config["training"],
        "dataset": config["dataset"],
        "seed": seed,
        "metrics": metrics_history,
        "summary": summary,
        "legacy_source": "src/network3.py",
        "theano_version": getattr(theano, "__version__", "unknown"),
    }
    with open(config["artifact_path"], "w") as handle:
        json.dump(artifact, handle)
    meta = {
        "created_at": now(),
        "implementation": "network3",
        "architecture": architecture,
        "dataset": config["dataset"],
        "training": config["training"],
        "seed": seed,
        "metrics": metrics_history,
        "summary": summary,
        "legacy_source": "src/network3.py",
        "format": "neuralab-cnn-json",
        "theano_version": getattr(theano, "__version__", "unknown"),
    }
    with open(config["meta_path"], "w") as handle:
        json.dump(meta, handle)
    emit({
        "type": "done",
        "summary": clean(summary),
        "metrics": clean(metrics_history),
        "artifact_path": config["artifact_path"],
        "meta_path": config["meta_path"],
        "meta": clean(meta),
    })


def main():
    raw = sys.stdin.read()
    config = json.loads(raw)
    try:
        emit({"type": "status", "status": "running", "message": "Worker started", "at": now()})
        if config["architecture"]["implementation"] == "network3":
            train_cnn(config)
        else:
            train_feedforward(config)
    except Exception as exc:
        emit({
            "type": "error",
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "at": now(),
        })
        sys.exit(1)


if __name__ == "__main__":
    main()
