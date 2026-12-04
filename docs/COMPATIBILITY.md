# Compatibility

Neural Lab runs the original Python 2.6/2.7 code natively. This document records
the exact runtime that was validated, the constraints that follow from it, and
what the application does when a capability is unavailable.

---

## 1. Validated runtime

### Python 2.7 worker (Legacy execution)

| Component | Version | Notes |
| --- | --- | --- |
| Python | 2.7.18 | Native Windows interpreter at `.runtime/python27/python.exe`. |
| NumPy | 1.13.3 | Last 1.13 line compatible with Python 2.7. |
| SciPy | 1.2.3 | `0.19.1` failed to build on this host; `1.2.3` imports and runs. |
| six | 1.17.0 | Required by Theano. |
| Theano | 0.7.0 | Matches the version range in the original `network3.py`. |

### Python 3 backend

| Component | Version |
| --- | --- |
| Python | 3.12.10 |
| FastAPI | 0.115.12 |
| Starlette | 0.46.2 |
| Uvicorn | 0.34.0 |
| Pydantic | 2.11.3 |
| httpx (tests) | 0.28.1 |
| pytest (tests) | 8.3.5 |

### Frontend

| Component | Version |
| --- | --- |
| Node.js | 20+ (validated on the host Node install) |
| React | 19.1 |
| React Router | 7.6 |
| Vite | 6.4 |
| TypeScript | 5.8 |
| Recharts | 2.15 |
| lucide-react | 0.468 |

---

## 2. Theano configuration

The original `network3.py` contains:

```python
GPU = True
if GPU:
    ...
    theano.config.device = 'gpu'
```

On a CPU-only host that branch would fail at import. Neural Lab sets
`THEANO_FLAGS` **before** importing the module:

```
device=cpu,floatX=float32,cxx=,compiledir=<repo>/.runtime/theano-cache
```

* `device=cpu` — no CUDA.
* `floatX=float32` — the original CNN code assumes float32.
* `cxx=` — disable the C++ compiler. Theano 0.7 would otherwise try to compile
  its C VM with `g++`, which is not installed. The pure-Python VM is slower but
  functionally equivalent.
* `compiledir` — keeps the Theano cache inside the workspace.

The original GPU code path is preserved in source but is **not exercised**.

---

## 3. Compatibility matrix

| Capability | `network.py` | `network2.py` | `network3.py` |
| --- | --- | --- | --- |
| Train from scratch | ✅ | ✅ | ✅ |
| Validation metrics | derived* | ✅ original | ✅ original accuracy |
| Training cost | derived* | ✅ original | ❌ not exposed |
| Training accuracy | derived* | ✅ original | ❌ not exposed |
| Test accuracy | ✅ original print | ✅ original | ✅ original print |
| L2 regularization | ❌ | ✅ | ✅ (`lmbda`) |
| Quadratic cost | ✅ | ✅ | ❌ (softmax NLL) |
| Cross-entropy cost | ❌ | ✅ | ✅ (implicit) |
| Sigmoid | ✅ | ✅ | ✅ |
| Tanh / ReLU | ❌ | ❌ | ✅ |
| Convolution / pooling | ❌ | ❌ | ✅ |
| Save artifact | Neural Lab wrapper | original JSON | Neural Lab CNN JSON |
| Load original artifact | wrapper only | ✅ original | wrapper only |
| Per-sample gradients | ✅ `backprop` | ✅ `backprop` | ✅ `theano.grad` |
| Per-layer activations | ✅ instrumented | ✅ instrumented | ✅ original graph |
| Checkpoints | ✅ | ✅ | ✅ |

\* `network.py` has no monitors. Neural Lab derives a quadratic cost and
accuracy from the same network state and marks the rows `derived`. See
`LEGACY_INTEGRATION_MAP.md`.

---

## 4. Dataset compatibility

Only the bundled MNIST dataset (`data/mnist.pkl.gz`) is supported. The original
`mnist_loader.py` expects the file at `../data/mnist.pkl.gz` relative to the
process working directory, so every Python 2.7 worker runs with `cwd=src`.

Custom datasets are **not implemented**. The Settings page lists this explicitly.
Uploading or synthesising data is out of scope because it would change the
computational meaning of the original programs.

---

## 5. Performance characteristics

The pure-Python Theano VM is the main performance constraint.

| Workload | Observed order of magnitude |
| --- | --- |
| Load MNIST through `mnist_loader` | < 1 s |
| Feedforward `network.py` evaluation | milliseconds |
| CNN graph build + first compile | seconds |
| CNN forward inference | ~25 ms |
| CNN training, 200 images, 1 epoch | ~10 s |

Full-MNIST CNN training on this runtime is impractically slow. The UI:

* defaults CNN experiments to small subsets (200–1000 images);
* shows an estimate before launch and labels it as an estimate;
* warns that full MNIST will take a long time.

Feedforward `network.py`/`network2.py` are much faster but still pure Python; the
UI defaults to subsets for quick iteration.

---

## 6. Platform notes

* Developed and validated on Windows with PowerShell. The backend and workers
  use only standard library process APIs plus the pinned packages.
* The Python 2.7 interpreter is a native Windows build. It is not portable to
  another OS by copying the `.runtime` directory; rerun the setup script on the
  target platform.
* `.runtime/`, `.venv/` and `.neuralab/` are gitignored. They are reproducible
  from the setup script and the pinned requirements.
* No CUDA, no GPU, no cloud inference.

---

## 7. Known incompatibilities and honest limitations

| Limitation | Effect | Handling |
| --- | --- | --- |
| No C++ compiler | Theano uses the slow Python VM. | `cxx=` is set; training warns and defaults to subsets. |
| No GPU | `network3.py` GPU path unused. | Documented in Settings. |
| `network3.SGD` has no loss monitor | No CNN training loss/accuracy. | Absent from the UI; never fabricated. |
| `network.py` has no monitors | Training/validation metrics must be derived. | Labelled `derived` in every row. |
| No resume | Interrupted SGD cannot continue. | Checkpoints are separate artifacts only. |
| Fixed feedforward activations | Only sigmoid for `network`/`network2`. | Editor rejects other choices. |
| Original save formats | `network.py`/`network3.py` have no portable save. | Neural Lab JSON wrappers; `network2` stays original. |
| Python 2 EOL | No security updates. | Local, single-user, no network exposure by default. |

---

## 8. Reproducibility

* Experiment seeds are recorded and passed to NumPy/Theano where the original
  code allows it.
* Artifacts, metrics and event logs are persisted; exports are raw.
* The comparison views read stored artifacts and never retrain.
* Numerical compatibility tests assert that the adapter's predictions and
  gradients equal direct calls into the original modules (see
  `backend/tests/test_numerical.py`).
