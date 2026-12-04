# Implementation Roadmap

This document records what has been built, what was verified, and what remains.
It is intentionally explicit about incomplete or unsupported capabilities.

Status legend: **Done** · **Partial** · **Not implemented** · **Blocked**

---

## Phase 0 — Legacy audit and native runtime

| Item | Status | Notes |
| --- | --- | --- |
| Audit all original files | Done | `network.py`, `network2.py`, `network3.py`, `mnist_loader.py`, `mnist_svm.py`, `conv.py`, `expand_mnist.py`, `mnist_average_darkness.py`. |
| Native Python 2.7 runtime | Done | 2.7.18 at `.runtime/python27`. |
| NumPy / SciPy / six / Theano | Done | 1.13.3 / 1.2.3 / 1.17.0 / 0.7.0. |
| Theano CPU pure-Python VM | Done | `device=cpu,floatX=float32,cxx=,compiledir=.runtime/theano-cache`. |
| Verify `network.py` loads MNIST and evaluates | Done | Real random-network accuracy observed. |
| Verify `network3.py` graph, inference, 1-epoch training | Done | ~25 ms inference; ~10 s for 200 images / epoch. |

---

## Phase 1 — Backend adapter

| Item | Status | Notes |
| --- | --- | --- |
| FastAPI application | Done | `backend/app/main.py`. |
| Config and runtime paths | Done | `config.py`, env overrides. |
| SQLite persistence | Done | `db.py`, no ORM. |
| Request schemas | Done | `schemas.py`. |
| Architecture validation and dimension resolution | Done | `validation.py`, feedforward + CNN. |
| Python 2.7 inspection service | Done | `workers/legacy_service.py`, JSON lines. |
| Python 2.7 training worker | Done | `workers/train_worker.py`. |
| Python 3 service client | Done | `app/legacy_service.py`. |
| Background supervisor | Done | `app/jobs.py`, checkpoints and model registration. |
| Routers | Done | health, datasets, architectures, experiments, models, CNN. |
| SSE progress stream | Done | `GET /api/experiments/{id}/events`. |
| Experiment history and export | Done | JSON and CSV. |
| NaN/Infinity sanitisation | Done | Worker emits strict JSON; non-finite values become `null`. |
| CNN gradient extraction | Done | `theano.grad` of the original `SoftmaxLayer.cost`. |
| Multi-conv artifact shape fallback | Done | Resolved layer metadata merged from the artifact. |

### Bugs fixed during integration

* `network2` final evaluation called a nonexistent `Network.evaluate`; now uses
  the original `accuracy(test_data)`.
* Python 2 `for line in sys.stdin` blocked on pipes; switched to `readline()`.
* `PredictRequest.layer` now defaults to `None`.
* CNN convolution layer weights are exposed as `filters`; gradient tensors are
  only rendered as heatmaps when 2-D, with 4-D filter gradients kept separate.
* `normalizeCnnLayers` used a layer's *output* width as the next layer's input
  width; fixed to use the resolved input shape. The Network Editor now calls it
  whenever the CNN stack changes, so submitted `n_in` values are always in sync.
* `THEANO_FLAGS` embedded a raw Windows path; Theano's flag parser consumed the
  backslashes and created a mangled cache directory in the repository root. The
  path is now emitted with forward slashes.

---

## Phase 2 — Frontend

| Item | Status | Notes |
| --- | --- | --- |
| Vite + React + TypeScript foundation | Done | React 19, Vite 6, strict TS. |
| Design system and dark theme | Done | `styles.css`, reusable UI primitives. |
| API client and hooks | Done | `api/client.ts`, `hooks.ts`. |
| Overview | Done | Runtime status, readiness, recent runs. |
| Playground | Done | Presets, architecture editor, validation, launch, live dashboard. |
| Network Editor | Done | Feedforward/CNN editing, resolved dimensions, save/load. |
| Training | Done | Run list, live dashboard, filters, active workers. |
| CNN Explorer | Done | Conv filters, conv/pool/activation tensors, predictions. |
| Weights & Biases | Done | Overview, sample inspection, gradients, comparison. |
| Datasets | Done | Real MNIST samples, label histograms, pixel matrix. |
| Models | Done | Library, import, download, delete, compare. |
| Experiments | Done | Archive, compare, export, clone, delete. |
| Settings | Done | Runtime diagnostics, limitations, storage. |
| Routing | Done | `App.tsx`, all ten sections. |
| Frontend build | Done | `npm run build` passes (bundle-size warning only). |
| Frontend unit tests | Done | 19 tests across format, config and UI primitives. |

---

## Phase 3 — Documentation and tooling

| Item | Status | Notes |
| --- | --- | --- |
| `docs/LEGACY_INTEGRATION_MAP.md` | Done | File/function-level mapping and instrumentation. |
| `docs/ARCHITECTURE.md` | Done | System design, data flow, persistence. |
| `docs/COMPATIBILITY.md` | Done | Validated versions and compatibility matrix. |
| `docs/IMPLEMENTATION_ROADMAP.md` | Done | This document. |
| `scripts/setup.ps1` | Done | Checks/installs runtime, venv, packages, frontend deps. |
| `scripts/run.ps1` | Done | Builds the SPA and serves everything from FastAPI. |
| `scripts/dev.ps1` | Done | Backend reload + Vite dev server. |
| `scripts/test.ps1` | Done | Backend and frontend test runner. |
| `scripts/e2e_check.py` | Done | Real training + inspection workflow against a temporary data directory. |
| `requirements-backend.txt` | Done | Pinned Python 3 dependencies. |
| `requirements-legacy.txt` | Done | Validated Python 2.7 dependency set. |
| README Neural Lab section | Done | Setup, run, tests, limitations. |
| `.gitignore` | Done | Runtime, venv, data, build outputs. |

---

## Phase 4 — Verification results

### Backend tests

Command:

```powershell
$env:PYTHONPATH = (Get-Location)
.venv\Scripts\python.exe -m pytest backend/tests -q
```

Result: **24 passed, 1 skipped** (the skipped test is the slow CNN test).

Coverage:

* `test_validation.py` — feedforward and CNN validation, dimension resolution,
  parameter counts, explicit rejection of unsupported layouts.
* `test_api.py` — health, system, dataset catalog, presets, validation endpoint,
  saved-architecture CRUD, model/experiment listing, legacy handshake, MNIST
  summary through the original loader.
* `test_numerical.py` — trains a tiny `network2` and `network` model with the
  original Python 2.7 code, then asserts the adapter's predictions and gradients
  match the original `feedforward`/`backprop` numerically.

### Slow CNN numerical test

```powershell
$env:NEURALAB_SLOW_TESTS = "1"
.venv\Scripts\python.exe -m pytest backend/tests/test_numerical.py::test_cnn_forward_matches_original -q
```

Result: **1 passed**. The original Theano graph's probabilities match the
adapter's inspection payload, and gradients are present for every layer.

### Frontend tests

```powershell
cd frontend
npm test
```

Result: **19 passed**.

### Frontend build

```powershell
cd frontend
npm run build
```

Result: **success**. One Vite warning about a chunk larger than 500 kB.

### End-to-end run

A full API workflow was executed against a temporary data directory:

1. `POST /api/experiments` for `network2` (200 train / 100 validation / 100 test,
   1 epoch).
2. Polled to `completed`; one real metric row persisted.
3. Inspected the registered model: overview, prediction, gradients, activations.
4. Repeated for `network3` (200 images, 1 epoch, 2 filters).
5. Verified real CNN tensors and `theano.grad` gradients.
6. Verified history events, CSV export, model listing and prediction endpoints.

Result: **E2E OK**.

### Static serving

The built SPA is served by FastAPI:

* `/` → `index.html` (200, `text/html`)
* `/playground` → SPA fallback (200)
* `/assets/*.js` → built bundle (200, `text/javascript`)
* `/api/health` → 200

---

## Phase 5 — Remaining work

### Not implemented (by design or scope)

| Item | Status | Reason / next step |
| --- | --- | --- |
| Training resume | Not implemented | The original `SGD` loops start from initialisation; resuming would require changing the algorithms. Checkpoints remain separate artifacts. |
| GPU / CUDA execution | Not implemented | No CUDA host; the original GPU branch is preserved but unused. |
| Custom datasets | Not implemented | Would change the meaning of the original programs. The loader is MNIST-specific. |
| Arbitrary feedforward activations | Not implemented | `network.py`/`network2.py` hard-code sigmoid. |
| Per-epoch CNN training loss | Not available | `network3.SGD` does not expose it. The UI shows validation/test accuracy only. |
| Editing parameters in place | Not implemented | Inspection is read-only to protect artifact integrity. |
| Multi-user / authentication | Not implemented | Local single-user application. |
| Cloud or remote execution | Not implemented | Local-first by design. |

### Recommended follow-up engineering

| Item | Priority | Notes |
| --- | --- | --- |
| Code-split the frontend bundle | Medium | Vite reports an ~870 kB chunk. Use route-level `React.lazy` and manual chunks. |
| Cancellation integration test | Medium | Unit-level cancellation works; add a test that terminates a running worker and asserts persisted state. |
| Checkpoint resume from artifacts | High effort | Would require a new training loop that loads parameters and continues; must be clearly labelled as an extension, not original behaviour. |
| Cross-platform setup scripts | Medium | Current scripts target Windows/PowerShell. Add POSIX equivalents and a Linux Python 2.7 path. |
| More frontend integration tests | Medium | Add tests for the Playground launch flow and Training stream merge. |
| Accessibility audit | Medium | Keyboard focus, ARIA labels and colour contrast in charts. |
| Larger CNN verification | Low | Validate a 2-conv architecture end-to-end; the backend now supports it. |
| Python 2.7 packaging | Low | `.runtime` is machine-specific; document reproducible installation per OS. |

---

## Phase 6 — Authorization and delivery

* No merge to `main` has been performed. The work is in the working tree only.
* The original `src/` files remain unmodified.
* The application runs locally; no external services are contacted for
  computation.
