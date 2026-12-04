"""Neural Lab Legacy inspection service (runs under Python 2.7).

The service imports the ORIGINAL source modules from ``src/`` and exposes
read-only operations over JSON lines on stdout.  Original ``print`` output is
redirected to stderr so the protocol stream stays clean.

It never implements a neural-network algorithm. It calls original methods
(``feedforward``, ``backprop``, ``total_cost``, ``accuracy``), and uses
non-invasive instrumentation (temporarily wrapping ``sigmoid`` or recording the
symbolic outputs of the original ``conv2d``/``max_pool_2d`` calls) to observe
intermediate values produced by the original computation.
"""
from __future__ import print_function

import json
import math
import os
import sys
import time
import traceback

PROTO = sys.stdout
sys.stdout = sys.stderr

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

_DATA = None
_NETWORK3 = None
_THEANO = None
_T = None
_MODEL_CACHE = {}
_CNN_GRAPH_CACHE = {}


def sanitize(value):
    """Replace NaN/Infinity so the protocol stream stays valid strict JSON.

    Legacy computations can legitimately overflow (for example a diverging
    learning rate). The adapter must never emit ``NaN`` or ``Infinity`` because
    Python 3's json parser rejects them. We replace them with ``None`` and keep
    the surrounding record intact.
    """
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, np.generic):
        return sanitize(value.item())
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, dict):
        return dict((k, sanitize(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


def emit(payload):
    PROTO.write(json.dumps(sanitize(to_py(payload)), ensure_ascii=False) + "\n")
    PROTO.flush()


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


def rounded(value, digits=6):
    if isinstance(value, np.ndarray):
        return np.round(value.astype(np.float64), digits).tolist()
    if isinstance(value, np.generic):
        return round(float(value), digits)
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, float):
        return round(value, digits)
    return value


def array_stats(array):
    a = np.asarray(array, dtype=np.float64)
    if a.size == 0:
        return {"shape": list(a.shape), "count": 0}
    abs_a = np.abs(a)
    return {
        "shape": list(a.shape),
        "count": int(a.size),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "norm": float(np.linalg.norm(a)),
        "abs_mean": float(abs_a.mean()),
        "sparsity": float((abs_a < 1e-8).mean()),
    }


def histogram(array, bins=40):
    a = np.asarray(array, dtype=np.float64).ravel()
    if a.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(a, bins=bins)
    return {"bins": edges.tolist(), "counts": counts.tolist()}


def load_raw():
    global _DATA
    if _DATA is None:
        _DATA = mnist_loader.load_data()
    return _DATA


def split_data(split):
    tr, va, te = load_raw()
    if split == "training":
        return tr
    if split == "validation":
        return va
    return te


def sample(split, index):
    xs, ys = split_data(split)
    index = int(index)
    if index < 0 or index >= len(xs):
        raise ValueError("Sample index %s is outside the %s split (size %s)" % (index, split, len(xs)))
    x = np.asarray(xs[index], dtype=np.float64).reshape(784, 1)
    label = int(ys[index])
    return x, label


def vectorized(label):
    return mnist_loader.vectorized_result(label)


def label_distribution(labels):
    values = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(values, minlength=10)
    return [int(c) for c in counts]


def dataset_summary():
    tr, va, te = load_raw()
    result = {}
    for name, data in (("training", tr), ("validation", va), ("test", te)):
        xs, ys = data
        result[name] = {
            "count": int(len(xs)),
            "image_shape": [28, 28],
            "input_dim": 784,
            "labels": label_distribution(ys),
            "pixel_min": float(np.min(xs)),
            "pixel_max": float(np.max(xs)),
            "pixel_mean": float(np.mean(xs)),
        }
    return {
        "name": "mnist",
        "source": "src/mnist_loader.py",
        "description": "MNIST handwritten digits loaded by the original mnist_loader.load_data().",
        "splits": result,
        "classes": 10,
        "preprocessing": "Original loader: 784-value float images, labels 0-9; network2 training targets are vectorized on demand.",
    }


def dataset_samples(split, offset, limit):
    xs, ys = split_data(split)
    offset = max(0, int(offset))
    limit = min(max(1, int(limit)), 60)
    out = []
    for index in range(offset, min(len(xs), offset + limit)):
        out.append({
            "index": index,
            "label": int(ys[index]),
            "image": rounded(np.asarray(xs[index], dtype=np.float64).reshape(28, 28), 4),
        })
    return {"split": split, "offset": offset, "limit": limit, "total": int(len(xs)), "samples": out}


def load_network_model(model):
    path = model["artifact_path"]
    implementation = model.get("implementation")
    if implementation == "network2":
        return network2.load(path), "network2"
    with open(path, "r") as handle:
        data = json.load(handle)
    net = network.Network(data["sizes"])
    net.weights = [np.array(w, dtype=np.float64) for w in data["weights"]]
    net.biases = [np.array(b, dtype=np.float64) for b in data["biases"]]
    return net, "network"


def _activation_module(implementation):
    return network2 if implementation == "network2" else network


def capture_feedforward(net, implementation, x):
    """Run the original feedforward while recording each sigmoid output.

    ``feedforward`` calls the module-level ``sigmoid`` exactly once per layer,
    so the recorded list is the real layer activation sequence.
    """
    module = _activation_module(implementation)
    original = module.sigmoid
    recorded = []

    def recorder(z):
        value = original(z)
        recorded.append(value)
        return value

    module.sigmoid = recorder
    try:
        output = net.feedforward(x)
    finally:
        module.sigmoid = original
    return output, recorded


def network_overview(net, implementation, layer=None, include_values=True):
    weights = [np.asarray(w) for w in net.weights]
    biases = [np.asarray(b) for b in net.biases]
    layers = []
    for index, (w, b) in enumerate(zip(weights, biases)):
        entry = {
            "index": index,
            "name": "Layer %d -> %d" % (w.shape[1], w.shape[0]),
            "weight_shape": list(w.shape),
            "bias_shape": list(b.shape),
            "weight_stats": array_stats(w),
            "bias_stats": array_stats(b),
            "weight_histogram": histogram(w),
            "bias_histogram": histogram(b),
        }
        if include_values and layer is not None and int(layer) == index:
            entry["weights"] = rounded(w)
            entry["biases"] = rounded(b.reshape(-1, 1))
        layers.append(entry)
    return {
        "kind": "feedforward",
        "implementation": implementation,
        "sizes": [int(n) for n in net.sizes],
        "num_layers": int(net.num_layers),
        "parameter_count": int(sum(w.size for w in weights) + sum(b.size for b in biases)),
        "layers": layers,
        "activation": "sigmoid",
        "cost": "quadratic" if implementation == "network" else net.cost.__name__,
    }


def inspect_network(model, split, index, layer, include_values, include_gradients, include_activations):
    net, implementation = load_network_model(model)
    x, label = sample(split, index)
    output, recorded = capture_feedforward(net, implementation, x)
    flat_output = np.asarray(output).reshape(-1)
    predicted = int(np.argmax(flat_output))
    result = {
        "kind": "feedforward",
        "implementation": implementation,
        "sample": {
            "split": split,
            "index": int(index),
            "label": label,
            "image": rounded(x.reshape(28, 28), 4),
        },
        "prediction": {
            "predicted": predicted,
            "actual": label,
            "correct": bool(predicted == label),
            "output": rounded(flat_output),
            "probabilities": None,
            "scores": rounded(flat_output),
        },
        "overview": network_overview(net, implementation, layer=layer, include_values=include_values),
    }
    if include_activations:
        activations = [{"index": 0, "name": "Input", "shape": [784], "values": rounded(x.reshape(-1)) if include_values else None,
                        "stats": array_stats(x)}]
        for i, activation in enumerate(recorded):
            flat = np.asarray(activation).reshape(-1)
            activations.append({
                "index": i + 1,
                "name": "Layer %d" % (i + 1),
                "shape": [int(flat.size)],
                "values": rounded(flat) if include_values else None,
                "stats": array_stats(flat),
            })
        result["activations"] = activations
    if include_gradients:
        y = vectorized(label)
        nabla_b, nabla_w = net.backprop(x, y)
        gradients = []
        for i, (gw, gb) in enumerate(zip(nabla_w, nabla_b)):
            entry = {
                "index": i,
                "weight_gradient_stats": array_stats(gw),
                "bias_gradient_stats": array_stats(gb),
                "weight_gradient_histogram": histogram(gw),
                "bias_gradient_histogram": histogram(gb),
            }
            if include_values and layer is not None and int(layer) == i:
                entry["weight_gradients"] = rounded(gw)
                entry["bias_gradients"] = rounded(gb.reshape(-1, 1))
            gradients.append(entry)
        result["gradients"] = gradients
    return result


def predict_network(model, split, index):
    net, implementation = load_network_model(model)
    x, label = sample(split, index)
    output = np.asarray(net.feedforward(x)).reshape(-1)
    predicted = int(np.argmax(output))
    return {
        "kind": "feedforward",
        "predicted": predicted,
        "actual": label,
        "correct": bool(predicted == label),
        "output": rounded(output),
        "scores": rounded(output),
    }


# ---------------------------------------------------------------------------
# network3 / Theano CNN inspection
# ---------------------------------------------------------------------------

def import_network3():
    global _NETWORK3, _THEANO, _T
    if _NETWORK3 is None:
        import theano
        import theano.tensor as T
        import network3
        _THEANO = theano
        _T = T
        _NETWORK3 = network3
    return _NETWORK3


def activation_function(name):
    network3 = import_network3()
    if name == "tanh":
        return network3.tanh
    if name == "relu":
        return network3.ReLU
    return network3.sigmoid


def _install_conv_recorder():
    """Record symbolic conv/pool outputs produced by the ORIGINAL set_inpt.

    The wrapper replaces ``conv.conv2d`` and ``downsample.max_pool_2d`` only
    while ``ConvPoolLayer.set_inpt`` runs, records the returned symbolic
    variables, then restores the original functions. No computation is
    reimplemented.
    """
    network3 = import_network3()
    import theano.tensor.nnet.conv as conv_module
    import theano.tensor.signal.downsample as downsample_module

    original_set_inpt = network3.ConvPoolLayer.set_inpt

    def patched(self, inpt, inpt_dropout, mini_batch_size):
        original_conv = conv_module.conv2d
        original_pool = downsample_module.max_pool_2d

        def recording_conv(*args, **kwargs):
            out = original_conv(*args, **kwargs)
            self._nl_conv_out = out
            return out

        def recording_pool(*args, **kwargs):
            out = original_pool(*args, **kwargs)
            self._nl_pool_out = out
            return out

        conv_module.conv2d = recording_conv
        downsample_module.max_pool_2d = recording_pool
        try:
            return original_set_inpt(self, inpt, inpt_dropout, mini_batch_size)
        finally:
            conv_module.conv2d = original_conv
            downsample_module.max_pool_2d = original_pool

    network3.ConvPoolLayer.set_inpt = patched
    return original_set_inpt


def build_cnn_model(model, instrument=True):
    network3 = import_network3()
    architecture = model.get("architecture") or {}
    layer_configs = architecture.get("layers") or []
    artifact = model.get("artifact")
    if artifact is None:
        with open(model["artifact_path"], "r") as handle:
            artifact = json.load(handle)
    params = artifact.get("params") or []
    artifact_layers = (artifact.get("architecture") or {}).get("layers") or []
    if not layer_configs:
        layer_configs = artifact_layers

    layers = []
    for index, raw_config in enumerate(layer_configs):
        config = dict(raw_config)
        # The database stores the user's architecture without resolved input
        # shapes. Merge the artifact's resolved layer metadata so stacked
        # convolutions receive the correct image_shape.
        if index < len(artifact_layers):
            for key, value in artifact_layers[index].items():
                if key not in config or config[key] is None:
                    config[key] = value
        layer_type = config.get("type")
        if layer_type == "conv":
            input_shape = config.get("input_shape") or [1, 28, 28]
            channels, height, width = int(input_shape[0]), int(input_shape[1]), int(input_shape[2])
            layer = network3.ConvPoolLayer(
                filter_shape=(int(config["filters"]), int(config["in_channels"]),
                              int(config["filter_size"]), int(config["filter_size"])),
                image_shape=(1, channels, height, width),
                poolsize=(int(config["pool_size"]), int(config["pool_size"])),
                activation_fn=activation_function(config.get("activation", "sigmoid")),
            )
        elif layer_type == "fc":
            layer = network3.FullyConnectedLayer(
                n_in=int(config["n_in"]),
                n_out=int(config["n_out"]),
                activation_fn=activation_function(config.get("activation", "sigmoid")),
                p_dropout=float(config.get("p_dropout", 0.0)),
            )
        elif layer_type == "softmax":
            layer = network3.SoftmaxLayer(
                n_in=int(config["n_in"]),
                n_out=int(config["n_out"]),
                p_dropout=float(config.get("p_dropout", 0.0)),
            )
        else:
            raise ValueError("Unsupported CNN layer type: %s" % layer_type)
        if index < len(params):
            layer.w.set_value(np.asarray(params[index]["w"], dtype=_THEANO.config.floatX))
            layer.b.set_value(np.asarray(params[index]["b"], dtype=_THEANO.config.floatX))
        layers.append(layer)

    restore = None
    if instrument:
        restore = _install_conv_recorder()
    try:
        net = network3.Network(layers, 1)
    finally:
        if restore is not None:
            network3.ConvPoolLayer.set_inpt = restore
    return net, layers, artifact


def _compile(fn_input, outputs):
    return _THEANO.function([fn_input], outputs)


def cnn_inspect(model, split, index):
    net, layers, artifact = build_cnn_model(model, instrument=True)
    x, label = sample(split, index)
    x = np.asarray(x, dtype=_THEANO.config.floatX).reshape(1, 784)
    input_fn = _compile(net.x, net.layers[0].inpt)
    input_value = input_fn(x)

    # Real gradients of the original network3 cost with respect to the
    # original shared parameters. This is the same cost that SGD minimises.
    gradient_values = None
    gradient_error = None
    try:
        cost = net.layers[-1].cost(net)
        symbolic_grads = _THEANO.grad(cost, net.params)
        grad_fn = _THEANO.function([net.x, net.y], symbolic_grads)
        gradient_values = grad_fn(x, np.asarray([label], dtype="int32"))
    except Exception as exc:
        gradient_error = str(exc)

    result_layers = []
    final_probs = None
    final_scores = None
    predicted = None
    for layer_index, layer in enumerate(layers):
        layer_type = artifact["architecture"]["layers"][layer_index]["type"]
        entry = {
            "index": layer_index,
            "type": layer_type,
            "config": artifact["architecture"]["layers"][layer_index],
        }
        if layer_type == "conv":
            conv_fn = _compile(net.x, layer._nl_conv_out)
            pool_fn = _compile(net.x, layer._nl_pool_out)
            out_fn = _compile(net.x, layer.output)
            conv_value = np.asarray(conv_fn(x))
            pool_value = np.asarray(pool_fn(x))
            out_value = np.asarray(out_fn(x))
            filters = np.asarray(layer.w.get_value())
            entry.update({
                "filters": rounded(filters),
                "filter_stats": array_stats(filters),
                "filter_histogram": histogram(filters),
                "conv_shape": list(conv_value.shape),
                "conv_output": rounded(conv_value[0]),
                "conv_stats": array_stats(conv_value),
                "pool_shape": list(pool_value.shape),
                "pool_output": rounded(pool_value[0]),
                "pool_stats": array_stats(pool_value),
                "activation_shape": list(out_value.shape),
                "activation": rounded(out_value[0]),
                "activation_stats": array_stats(out_value),
                "bias": rounded(np.asarray(layer.b.get_value()).reshape(-1)),
            })
        elif layer_type == "fc":
            out_fn = _compile(net.x, layer.output)
            z_fn = _compile(net.x, layer.output.owner.inputs[0])
            out_value = np.asarray(out_fn(x))
            z_value = np.asarray(z_fn(x))
            weights = np.asarray(layer.w.get_value())
            entry.update({
                "n_in": int(weights.shape[0]),
                "n_out": int(weights.shape[1]),
                "activation": rounded(out_value[0]),
                "pre_activation": rounded(z_value[0]),
                "activation_stats": array_stats(out_value),
                "pre_activation_stats": array_stats(z_value),
                "weight_stats": array_stats(weights),
                "weight_histogram": histogram(weights),
                "bias": rounded(np.asarray(layer.b.get_value()).reshape(-1)),
                "bias_stats": array_stats(layer.b.get_value()),
                "weights": rounded(weights) if weights.size <= 200000 else None,
            })
        else:
            probs_fn = _compile(net.x, layer.output)
            scores_fn = _compile(net.x, layer.output.owner.inputs[0])
            probs = np.asarray(probs_fn(x))[0]
            scores = np.asarray(scores_fn(x))[0]
            final_probs = probs
            final_scores = scores
            predicted = int(np.argmax(probs))
            weights = np.asarray(layer.w.get_value())
            entry.update({
                "n_in": int(weights.shape[0]),
                "n_out": int(weights.shape[1]),
                "probabilities": rounded(probs),
                "scores": rounded(scores),
                "weight_stats": array_stats(weights),
                "weight_histogram": histogram(weights),
                "bias": rounded(np.asarray(layer.b.get_value()).reshape(-1)),
                "weights": rounded(weights) if weights.size <= 200000 else None,
            })
        result_layers.append(entry)

    if gradient_values is not None:
        for layer_index, entry in enumerate(result_layers):
            weight_grad = np.asarray(gradient_values[2 * layer_index])
            bias_grad = np.asarray(gradient_values[2 * layer_index + 1])
            entry["weight_gradient_stats"] = array_stats(weight_grad)
            entry["bias_gradient_stats"] = array_stats(bias_grad)
            entry["weight_gradient_histogram"] = histogram(weight_grad)
            entry["bias_gradient_histogram"] = histogram(bias_grad)
            if weight_grad.ndim == 2 and weight_grad.size <= 50000:
                entry["weight_gradients"] = rounded(weight_grad)
            if weight_grad.ndim > 2:
                # Convolutional filters are 4-D (filters, channels, h, w). Expose
                # the raw tensor separately and a 2-D summary for display.
                entry["filter_gradients"] = rounded(weight_grad)
                entry["filter_gradient_stats"] = array_stats(weight_grad)
                entry["filter_gradient_histogram"] = histogram(weight_grad)
            if bias_grad.size <= 50000:
                entry["bias_gradients"] = rounded(bias_grad.reshape(-1, 1))

    return {
        "kind": "cnn",
        "implementation": "network3",
        "sample": {
            "split": split,
            "index": int(index),
            "label": label,
            "image": rounded(np.asarray(x).reshape(28, 28), 4),
        },
        "prediction": {
            "predicted": predicted,
            "actual": label,
            "correct": bool(predicted == label),
            "probabilities": rounded(final_probs),
            "scores": rounded(final_scores),
        },
        "input_shape": list(input_value.shape),
        "layers": result_layers,
        "architecture": artifact.get("architecture"),
        "training": artifact.get("training"),
        "metrics": artifact.get("metrics"),
        "gradient_source": (
            "Theano T.grad of the original SoftmaxLayer.cost with respect to "
            "the original shared parameters (dropout active if configured)."
            if gradient_values is not None else None
        ),
        "gradient_error": gradient_error,
    }


def cnn_overview(model):
    net, layers, artifact = build_cnn_model(model, instrument=False)
    entries = []
    for index, layer in enumerate(layers):
        config = artifact["architecture"]["layers"][index]
        w = np.asarray(layer.w.get_value())
        b = np.asarray(layer.b.get_value())
        entries.append({
            "index": index,
            "type": config.get("type"),
            "config": config,
            "weight_shape": list(w.shape),
            "bias_shape": list(b.shape),
            "weight_stats": array_stats(w),
            "bias_stats": array_stats(b),
            "weight_histogram": histogram(w),
            "bias_histogram": histogram(b),
        })
    return {
        "kind": "cnn",
        "implementation": "network3",
        "architecture": artifact.get("architecture"),
        "parameter_count": int(sum(np.asarray(l.w.get_value()).size + np.asarray(l.b.get_value()).size for l in layers)),
        "layers": entries,
    }


def cnn_status():
    try:
        network3 = import_network3()
        return {
            "available": True,
            "theano_version": getattr(_THEANO, "__version__", "unknown"),
            "device": str(_THEANO.config.device),
            "floatX": str(_THEANO.config.floatX),
            "cxx": str(_THEANO.config.cxx),
            "layers": ["ConvPoolLayer", "FullyConnectedLayer", "SoftmaxLayer"],
            "activations": ["sigmoid", "tanh", "relu"],
            "notes": "Original network3.py executed with Theano 0.7 pure-Python VM (no source changes).",
        }
    except Exception as exc:
        return {"available": False, "error": str(exc), "traceback": traceback.format_exc()}


def handle(request):
    action = request.get("action")
    if action == "ping":
        return {
            "ok": True,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "network": "src/network.py",
            "network2": "src/network2.py",
            "mnist_loader": "src/mnist_loader.py",
            "pid": os.getpid(),
        }
    if action == "dataset_summary":
        return {"ok": True, "dataset": dataset_summary()}
    if action == "dataset_samples":
        return {"ok": True, "data": dataset_samples(request.get("split", "test"), request.get("offset", 0), request.get("limit", 12))}
    if action == "inspect_model":
        model = request["model"]
        if model.get("implementation") == "network3":
            return {"ok": True, "inspection": cnn_inspect(model, request.get("split", "test"), request.get("index", 0))}
        return {
            "ok": True,
            "inspection": inspect_network(
                model,
                request.get("split", "test"),
                request.get("index", 0),
                request.get("layer"),
                request.get("include_values", True),
                request.get("include_gradients", True),
                request.get("include_activations", True),
            ),
        }
    if action == "model_overview":
        model = request["model"]
        if model.get("implementation") == "network3":
            return {"ok": True, "overview": cnn_overview(model)}
        net, implementation = load_network_model(model)
        return {
            "ok": True,
            "overview": network_overview(
                net, implementation, layer=request.get("layer"), include_values=request.get("include_values", True)
            ),
        }
    if action == "predict":
        model = request["model"]
        if model.get("implementation") == "network3":
            inspection = cnn_inspect(model, request.get("split", "test"), request.get("index", 0))
            return {"ok": True, "prediction": inspection["prediction"], "sample": inspection["sample"]}
        return {"ok": True, "prediction": predict_network(model, request.get("split", "test"), request.get("index", 0))}
    if action == "cnn_status":
        return {"ok": True, "status": cnn_status()}
    raise ValueError("Unknown action: %s" % action)


def main():
    emit({"type": "ready", "pid": os.getpid()})
    # Python 2's ``for line in sys.stdin`` performs read-ahead on pipes and can
    # block until EOF. ``readline`` gives us the request/response behaviour the
    # protocol needs.
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("request_id")
            response = handle(request)
            response["request_id"] = request_id
            emit(response)
        except Exception as exc:
            emit({
                "request_id": request_id,
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
