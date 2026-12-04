"""Validation of experiment configurations against Legacy capabilities.

This module is intentionally pure metadata logic: it computes dimensions and
rejects configurations the original implementations cannot execute. It never
performs neural-network computation.
"""
from __future__ import annotations

from typing import Any

from .schemas import ArchitectureConfig, DatasetConfig, ExperimentCreate, LayerConfig

MNIST_INPUT = 784
MNIST_CLASSES = 10
MNIST_H = 28
MNIST_W = 28
FULL_COUNTS = {"training": 50000, "validation": 10000, "test": 10000}


def effective_counts(dataset: DatasetConfig) -> dict[str, int]:
    limits = {
        "training": dataset.train_limit,
        "validation": dataset.validation_limit,
        "test": dataset.test_limit,
    }
    return {
        split: (FULL_COUNTS[split] if limit is None else limit)
        for split, limit in limits.items()
    }


def _network_validation(config: ExperimentCreate) -> tuple[list[str], list[str], dict]:
    errors: list[str] = []
    warnings: list[str] = []
    arch = config.architecture
    sizes = arch.sizes

    if len(sizes) < 2:
        errors.append("A feedforward network needs at least an input and an output layer.")
    if any((not isinstance(n, int)) or n < 1 for n in sizes):
        errors.append("Every layer size must be a positive integer.")
    if sizes and sizes[0] != MNIST_INPUT:
        errors.append(f"MNIST input layer must have {MNIST_INPUT} neurons (got {sizes[0]}).")
    if sizes and sizes[-1] != MNIST_CLASSES:
        errors.append(f"MNIST output layer must have {MNIST_CLASSES} neurons (got {sizes[-1]}).")
    if len(sizes) > 8:
        warnings.append("Very deep fully-connected networks are slow in the original Python loops.")

    if arch.implementation == "network":
        if arch.cost != "quadratic":
            warnings.append("network.py has no cost selection; its implicit quadratic cost is used.")
        if arch.initialization != "default":
            warnings.append("network.py has one fixed Gaussian initializer; initialization selection is ignored.")
    else:
        if arch.cost == "quadratic":
            warnings.append("Quadratic cost with sigmoid output is supported, but converges more slowly than cross-entropy.")
        if arch.initialization == "large":
            warnings.append("The large initializer reproduces Chapter 1 behaviour and usually trains worse.")

    counts = effective_counts(config.dataset)
    for split, count in counts.items():
        if count < 1:
            errors.append(f"{split} split must contain at least one example.")
    if counts["training"] < config.training.mini_batch_size:
        errors.append("Training split is smaller than the mini-batch size.")
    if counts["training"] < 100:
        warnings.append("Fewer than 100 training examples: metrics will be very noisy.")

    parameter_count = 0
    weight_shapes = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        weight_shapes.append([n_out, n_in])
        parameter_count += n_out * n_in + n_out

    resolved = {
        "kind": "feedforward",
        "implementation": arch.implementation,
        "activation": "sigmoid",
        "cost": "quadratic" if arch.implementation == "network" else arch.cost,
        "initialization": "default" if arch.implementation == "network" else arch.initialization,
        "sizes": sizes,
        "input_dim": sizes[0] if sizes else None,
        "output_dim": sizes[-1] if sizes else None,
        "parameter_count": parameter_count,
        "weight_shapes": weight_shapes,
        "layers": [
            {
                "index": i,
                "name": "Input" if i == 0 else ("Output" if i == len(sizes) - 1 else f"Hidden {i}"),
                "type": "input" if i == 0 else "dense",
                "neurons": size,
            }
            for i, size in enumerate(sizes)
        ],
        "dataset": counts,
        "training": {
            "epochs": config.training.epochs,
            "mini_batch_size": config.training.mini_batch_size,
            "eta": config.training.eta,
            "lmbda": config.training.lmbda,
        },
        "metrics_available": {
            "training_cost": True,
            "training_accuracy": True,
            "evaluation_cost": True,
            "evaluation_accuracy": True,
            "gradients": True,
            "activations": True,
            "intermediate_layers": True,
            "training_cost_note": (
                "Derived from the quadratic cost implied by network.py's cost_derivative."
                if arch.implementation == "network"
                else "Computed by the original network2.total_cost()."
            ),
        },
    }
    return errors, warnings, resolved


def _cnn_layer_shape(layer: LayerConfig, channels: int, height: int, width: int) -> tuple[int, int, int, int]:
    params = 0
    if layer.type == "conv":
        filters = layer.filters or 0
        in_channels = layer.in_channels or 0
        filter_size = layer.filter_size or 0
        pool_size = layer.pool_size or 1
        conv_h = height - filter_size + 1
        conv_w = width - filter_size + 1
        out_h = conv_h // pool_size
        out_w = conv_w // pool_size
        params = filters * in_channels * filter_size * filter_size + filters
        return filters, out_h, out_w, params
    if layer.type == "fc":
        n_in = layer.n_in or 0
        n_out = layer.n_out or 0
        params = n_in * n_out + n_out
        return 1, 1, n_out, params
    n_in = layer.n_in or 0
    n_out = layer.n_out or 0
    params = n_in * n_out + n_out
    return 1, 1, n_out, params


def _cnn_validation(config: ExperimentCreate) -> tuple[list[str], list[str], dict]:
    errors: list[str] = []
    warnings: list[str] = []
    arch = config.architecture
    layers = arch.layers

    if not layers:
        errors.append("A CNN needs at least one layer.")
        return errors, warnings, {}

    if layers[-1].type != "softmax":
        errors.append("The final CNN layer must be a SoftmaxLayer (the original network3.SGD requires it).")
    if sum(1 for layer in layers if layer.type == "softmax") != 1:
        errors.append("Exactly one SoftmaxLayer is required.")

    channels, height, width = 1, MNIST_H, MNIST_W
    flattened = channels * height * width
    seen_fc = False
    seen_softmax = False
    resolved_layers: list[dict[str, Any]] = []
    parameter_count = 0

    for index, layer in enumerate(layers):
        if seen_softmax:
            errors.append(f"Layer {index + 1}: no layers may follow the SoftmaxLayer.")
            continue

        if layer.type == "conv":
            if seen_fc:
                errors.append(f"Layer {index + 1}: convolutional layers must precede fully-connected layers.")
            filters = layer.filters or 0
            in_channels = layer.in_channels or 0
            filter_size = layer.filter_size or 0
            pool_size = layer.pool_size or 0
            if filters < 1:
                errors.append(f"Layer {index + 1}: filter count must be at least 1.")
            if in_channels != channels:
                errors.append(
                    f"Layer {index + 1}: in_channels is {in_channels}, but the previous output has {channels} channel(s)."
                )
            if filter_size < 1 or filter_size > min(height, width):
                errors.append(
                    f"Layer {index + 1}: filter size {filter_size} does not fit a {height}x{width} input."
                )
            if pool_size < 1:
                errors.append(f"Layer {index + 1}: pool size must be at least 1.")
            if filter_size >= 1 and pool_size >= 1:
                out_channels, out_h, out_w, params = _cnn_layer_shape(layer, channels, height, width)
                if out_h < 1 or out_w < 1:
                    errors.append(
                        f"Layer {index + 1}: convolution/pooling produces an empty feature map "
                        f"({out_h}x{out_w}). Reduce the filter or pool size."
                    )
                if layer.p_dropout:
                    warnings.append(f"Layer {index + 1}: the original ConvPoolLayer has no dropout; p_dropout is ignored.")
                input_shape = [channels, height, width]
                output_shape = [out_channels, out_h, out_w]
                resolved_layers.append({
                    "index": index,
                    "name": f"Conv+Pool {index + 1}",
                    "type": "conv",
                    "filters": filters,
                    "in_channels": in_channels,
                    "filter_size": filter_size,
                    "pool_size": pool_size,
                    "activation": layer.activation,
                    "input_shape": input_shape,
                    "output_shape": output_shape,
                    "parameters": params,
                })
                parameter_count += params
                channels, height, width = out_channels, out_h, out_w
                flattened = channels * height * width

        elif layer.type == "fc":
            seen_fc = True
            n_in = layer.n_in or 0
            n_out = layer.n_out or 0
            if n_in != flattened:
                errors.append(
                    f"Layer {index + 1}: n_in is {n_in}, but the previous output flattens to {flattened} values."
                )
            if n_out < 1:
                errors.append(f"Layer {index + 1}: n_out must be at least 1.")
            if layer.p_dropout < 0 or layer.p_dropout > 1:
                errors.append(f"Layer {index + 1}: p_dropout must be between 0 and 1.")
            input_shape = [channels, height, width]
            output_shape = [1, 1, n_out]
            params = n_in * n_out + n_out
            resolved_layers.append({
                "index": index,
                "name": f"Fully Connected {index + 1}",
                "type": "fc",
                "n_in": n_in,
                "n_out": n_out,
                "activation": layer.activation,
                "p_dropout": layer.p_dropout,
                "input_shape": input_shape,
                "output_shape": output_shape,
                "parameters": params,
            })
            parameter_count += params
            channels, height, width = 1, 1, n_out
            flattened = n_out

        else:  # softmax
            seen_softmax = True
            n_in = layer.n_in or 0
            n_out = layer.n_out or 0
            if n_in != flattened:
                errors.append(
                    f"Layer {index + 1}: n_in is {n_in}, but the previous output flattens to {flattened} values."
                )
            if n_out != MNIST_CLASSES:
                errors.append(f"Layer {index + 1}: SoftmaxLayer must have {MNIST_CLASSES} outputs for MNIST (got {n_out}).")
            input_shape = [channels, height, width]
            output_shape = [1, 1, n_out]
            params = n_in * n_out + n_out
            resolved_layers.append({
                "index": index,
                "name": "Softmax",
                "type": "softmax",
                "n_in": n_in,
                "n_out": n_out,
                "p_dropout": layer.p_dropout,
                "input_shape": input_shape,
                "output_shape": output_shape,
                "parameters": params,
            })
            parameter_count += params
            channels, height, width = 1, 1, n_out
            flattened = n_out

    if not any(layer.type == "conv" for layer in layers):
        warnings.append("This architecture has no convolutional layer; network2 is usually faster for plain feedforward models.")

    counts = effective_counts(config.dataset)
    batch = config.training.mini_batch_size
    for split, count in counts.items():
        if count < batch:
            errors.append(
                f"{split} split ({count}) is smaller than mini_batch_size ({batch}). "
                "network3's graph is compiled for a fixed mini-batch size."
            )
        elif count % batch:
            warnings.append(
                f"{split} split: {count % batch} example(s) will be dropped because the original "
                "network3 code uses fixed-size mini-batches and integer division."
            )

    image_epochs = counts["training"] * config.training.epochs
    if image_epochs > 5000:
        warnings.append(
            f"This run processes {image_epochs:,} image-epochs through Theano's pure-Python VM. "
            "It can take many minutes. Start with a 200-1,000 image subset to verify the pipeline."
        )
    if config.training.monitor_training_cost:
        warnings.append("network3 does not expose a per-epoch training loss; only validation/test accuracy are reported.")
    if config.training.lmbda:
        warnings.append("L2 regularization is applied by the original network3.SGD to every parameter, including biases.")

    resolved = {
        "kind": "cnn",
        "implementation": "network3",
        "layers": resolved_layers,
        "input_shape": [1, MNIST_H, MNIST_W],
        "output_dim": MNIST_CLASSES,
        "parameter_count": parameter_count,
        "dataset": counts,
        "training": {
            "epochs": config.training.epochs,
            "mini_batch_size": batch,
            "eta": config.training.eta,
            "lmbda": config.training.lmbda,
        },
        "metrics_available": {
            "training_cost": False,
            "training_accuracy": False,
            "evaluation_cost": False,
            "evaluation_accuracy": True,
            "test_accuracy": True,
            "gradients": True,
            "activations": True,
            "intermediate_layers": True,
            "training_cost_note": "network3.SGD reports validation/test accuracy only.",
        },
    }
    return errors, warnings, resolved


def validate_experiment(config: ExperimentCreate) -> dict[str, Any]:
    if config.architecture.implementation == "network3":
        errors, warnings, resolved = _cnn_validation(config)
    else:
        errors, warnings, resolved = _network_validation(config)

    # Global sanity checks.
    if config.dataset.name not in {"mnist"}:
        errors.append(f"Unsupported dataset: {config.dataset.name}")
    if config.training.mini_batch_size > 1000:
        errors.append("mini_batch_size must be 1000 or less.")

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "resolved": resolved,
    }
