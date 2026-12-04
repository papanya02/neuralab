# Legacy Integration Map

Neural Lab is a read/write **adapter** around the original Michael Nielsen
repository. The files in `src/` are treated as immutable. Nothing in Neural Lab
re-implements a learning algorithm, a cost function, an activation function, a
gradient, a convolution, a pooling operation or a softmax. Every number shown in
the UI is either read from an original artifact or produced by the original code
executing inside a Python 2.7 process.

This document maps each original source file to the adapter surface that uses it.

---

## 1. Original files (unmodified)

| File | Role | Python | Imported by |
| --- | --- | --- | --- |
| `src/network.py` | Basic feedforward network: quadratic cost, sigmoid, mini-batch SGD. | 2.7 | `backend/workers/legacy_service.py`, `backend/workers/train_worker.py` |
| `src/network2.py` | Improved feedforward network: quadratic/cross-entropy cost, L2 regularization, JSON save/load, evaluation monitors. | 2.7 | same |
| `src/network3.py` | Theano CNN: `ConvPoolLayer`, `FullyConnectedLayer`, `SoftmaxLayer`, `SGD`, sigmoid/tanh/ReLU. | 2.7 + Theano 0.7 | `backend/workers/legacy_service.py`, `backend/workers/train_worker.py` |
| `src/mnist_loader.py` | Loads `data/mnist.pkl.gz`, returns `(training_data, validation_data, test_data)` with 784-vectors and 10-vectors. | 2.7 | `legacy_service.py`, `train_worker.py` |
| `src/conv.py` | Standalone `conv2d`/`max_pool_2d` demos. | 2.7 | Not used by the adapter (kept for reference). |
| `src/expand_mnist.py` | MNIST expansion utility. | 2.7 | Not used by the adapter. |
| `src/mnist_svm.py` | SVM baseline. | 2.7 | Not used by the adapter. |
| `src/mnist_average_darkness.py` | Average-darkness baseline. | 2.7 | Not used by the adapter. |

The adapter never edits these files. It imports them and calls their public
methods. The only non-invasive instrumentation is described in section 5.
Workers run with `PYTHONDONTWRITEBYTECODE=1`, so importing the original modules
does not leave `.pyc` files inside `src/`.

---

## 2. `network.py` integration

| Original API | Adapter call | Endpoint / worker action |
| --- | --- | --- |
| `Network(sizes)` | Constructed from the validated architecture sizes. | `train_worker.py`, `legacy_service.py` |
| `Network.feedforward(a)` | Full forward pass for inspection and prediction. | `POST /api/models/{id}/inspect`, `GET /api/models/{id}/predict`, `GET /api/cnn/...` |
| `Network.SGD(training_data, epochs, mini_batch_size, eta, test_data)` | Training loop. Original `print` lines are parsed for per-epoch test accuracy. | `train_worker.py` (`implementation=network`) |
| `Network.evaluate(test_data)` | Final accuracy. | `train_worker.py` |
| `Network.backprop(x, y)` | Per-sample gradients (the same call SGD uses). | `legacy_service.py` inspection |
| `Network.cost_derivative(output, y)` | Used by the derived training-cost metric. | `legacy_service.py` inspection |

### Metric provenance for `network.py`

`network.py` has no cost monitor and no validation split in `SGD`. Therefore:

* **Test accuracy** is real: parsed from the original per-epoch `print`.
* **Training cost / training accuracy / validation cost / validation accuracy**
  are labelled `derived` or `instrumented`. The backend computes the quadratic
  cost from the same network state that SGD produced; it does not pretend the
  original module reported it.

The UI displays this label on every affected metric row and in the Settings page.

---

## 3. `network2.py` integration

| Original API | Adapter call | Endpoint / worker action |
| --- | --- | --- |
| `Network(sizes, cost)` | Constructed from the validated architecture. | `train_worker.py`, `legacy_service.py` |
| `QuadraticCost` / `CrossEntropyCost` | Selected from the architecture `cost` field. | `validation.py`, `train_worker.py` |
| `Network.SGD(...)` | Full training loop with original monitors. | `train_worker.py` |
| `Network.feedforward(a)` | Forward pass. | inspection / predict |
| `Network.backprop(x, y)` | Per-sample gradients. | inspection |
| `Network.total_cost(data, lmbda)` | Cost monitor. | training metrics |
| `Network.accuracy(data, convert)` | Accuracy monitor. | training metrics |
| `Network.save(filename)` | Writes the original JSON format. | model registration |
| `Network.load(filename)` | Loads the original JSON format. | inspection / import |
| `default_weight_initializer()` / `large_weight_initializer()` | Selected by `initialization`. | training |

All four `network2` monitors (training cost, training accuracy, evaluation cost,
evaluation accuracy) are real and come from the original module.

`network2.load()` uses `sys.modules[__name__]`; the worker imports the module as
`network2`, so the original loader works unchanged.

---

## 4. `network3.py` integration

| Original API | Adapter call | Endpoint / worker action |
| --- | --- | --- |
| `Network(layers, mini_batch_size)` | Constructed from the validated CNN architecture. | `train_worker.py`, `legacy_service.py` |
| `ConvPoolLayer(...)` | Built with `filter_shape`, `image_shape`, `poolsize`, `activation_fn`. | `legacy_service.build_cnn_model`, `train_worker` |
| `FullyConnectedLayer(...)` | Built with `n_in`, `n_out`, `activation_fn`, `p_dropout`. | same |
| `SoftmaxLayer(...)` | Final layer; required by `SGD`. | same |
| `Network.SGD(training_data, epochs, mini_batch_size, eta, validation_data, test_data, lmbda)` | Full training loop. | `train_worker.py` |
| `SoftmaxLayer.cost(net)` | Negative log-likelihood used for gradients. | `legacy_service.py` |
| `ConvPoolLayer.output` | Activation tensor. | CNN inspection |
| `FullyConnectedLayer.output` | Activation tensor. | CNN inspection |
| `SoftmaxLayer.output` | Class probabilities. | CNN inspection / prediction |
| `load_data_shared()` | Loads MNIST into Theano shared variables. | training / inspection |
| `shared(...)` | Original parameter initialisation. | training / inspection |

### Metric provenance for `network3.py`

`network3.SGD` prints **validation accuracy** each epoch and **test accuracy**
when validation improves. It does **not** expose a per-epoch training loss or
training accuracy. Neural Lab:

* persists real validation accuracy and the printed test accuracy;
* leaves training cost/accuracy **absent** (never invents a value);
* labels the CNN metrics with their source.

### Theano runtime

The original module sets `GPU = True` and tries to switch Theano to the GPU. The
adapter sets `THEANO_FLAGS=device=cpu,floatX=float32,cxx=,compiledir=<repo>/.runtime/theano-cache`
(forward slashes; Theano treats backslashes as escapes) before import. The
original GPU branch fails safely and the network runs on the CPU pure-Python VM.
No source change is made.

---

## 5. Non-invasive instrumentation

Two observation techniques are used, and only for inspection:

1. **Feedforward activations.** The worker temporarily replaces the module-level
   `sigmoid` name with a wrapper that records the array returned by the original
   `feedforward`. The original `feedforward` still computes the values; the
   wrapper only observes them. The name is restored in a `finally` block.
2. **CNN intermediate tensors.** The worker temporarily wraps
   `ConvPoolLayer.set_inpt` to capture the symbolic `conv2d` and `max_pool_2d`
   graph nodes created by the original layer. Those exact nodes are compiled with
   Theano and evaluated on the selected image. The original `set_inpt` is
   restored in a `finally` block.

Gradients:

* Feedforward: `Network.backprop(x, y)` (the original method).
* CNN: `theano.grad(net.layers[-1].cost(net), net.params)` — the same cost and
  parameters that `SGD` minimises.

No gradient is approximated, and no tensor is synthesised.

---

## 6. Data path

```
data/mnist.pkl.gz
        │
        ▼
src/mnist_loader.py  (Python 2.7)
        │  (training_data, validation_data, test_data)
        ▼
backend/workers/legacy_service.py  ── JSON lines ──►  backend/app/legacy_service.py
        │                                                     │
        ▼                                                     ▼
backend/workers/train_worker.py                      FastAPI routers (/api/...)
        │                                                     │
        ▼                                                     ▼
.neuralab/artifacts/*.json                            React frontend (Vite)
.neuralab/neuralab.db
```

`mnist_loader.py` resolves `../data/mnist.pkl.gz` relative to the current working
directory. Every Python 2.7 worker therefore runs with `cwd=src`.

---

## 7. Artifact formats

| Implementation | Artifact | Written by | Loaded by |
| --- | --- | --- | --- |
| `network.py` | Neural Lab JSON wrapper: `implementation`, `sizes`, `weights`, `biases`, `cost`. | `train_worker.py` | `legacy_service.py` |
| `network2.py` | Original `network2.Network.save()` JSON: `sizes`, `weights`, `biases`, `cost`. | `train_worker.py` | `network2.Network.load()` |
| `network3.py` | Neural Lab CNN JSON: `architecture`, `params`, `training`, `metrics`, `seed`. | `train_worker.py` | `legacy_service.build_cnn_model()` |

The `network2` artifact is byte-for-byte the original serialisation. The other
two formats are documented wrappers because the original modules do not provide
a portable save format for those cases.

---

## 8. What the adapter will not do

* It will not rewrite Python 2 source to Python 3.
* It will not patch `network.py`/`network2.py` to add new activations or costs.
* It will not emulate a GPU path that the environment cannot run.
* It will not fabricate CNN training loss, missing metrics, predictions,
  gradients or feature maps.
* It will not resume an interrupted SGD loop; the original loops always start
  from initialisation.
