# Architecture

Neural Lab is a local, single-user application with three layers:

```
┌───────────────────────────────────────────────────────────────┐
│  React frontend (Vite + TypeScript)                            │
│  Overview · Playground · Network Editor · Training ·           │
│  CNN Explorer · Weights & Biases · Datasets · Models ·         │
│  Experiments · Settings                                        │
└───────────────▲───────────────────────────────────────────────┘
                │ HTTP / JSON / Server-Sent Events
┌───────────────┴───────────────────────────────────────────────┐
│  FastAPI backend (Python 3.12)                                 │
│  routers/  ·  jobs.JobManager  ·  legacy_service.LegacyService │
│  SQLite (stdlib)  ·  artifact files in .neuralab/              │
└───────────────▲───────────────────────────────────────────────┘
                │ JSON lines on stdin/stdout, process boundary
┌───────────────┴───────────────────────────────────────────────┐
│  Python 2.7 runtime (.runtime/python27)                        │
│  workers/legacy_service.py  ·  workers/train_worker.py         │
│  imports the UNMODIFIED src/ modules                            │
└───────────────────────────────────────────────────────────────┘
```

The Python 2.7 boundary is deliberate. The original repository is Python 2.6/2.7
code, and `network3.py` requires Theano 0.6/0.7. Running it natively is the only
way to guarantee that the algorithms are genuinely the Legacy algorithms.

---

## Directory layout

```
.
├── src/                        # Original Legacy source — DO NOT MODIFY
├── data/mnist.pkl.gz           # Original MNIST pickle
├── backend/
│   ├── app/
│   │   ├── config.py           # Paths, runtime flags, env
│   │   ├── db.py               # SQLite schema + queries
│   │   ├── schemas.py          # Pydantic request models
│   │   ├── validation.py       # Architecture validation + dimension resolution
│   │   ├── legacy_service.py   # Python 3 client for the inspection service
│   │   ├── jobs.py             # Background training supervisor
│   │   ├── main.py             # FastAPI app, static frontend serving
│   │   └── routers/
│   │       ├── health.py       # /api/health, /api/legacy/status, /api/system
│   │       ├── datasets.py     # /api/datasets/mnist/*
│   │       ├── architectures.py# validate, presets, saved architectures
│   │       ├── experiments.py  # create/list/get/cancel/delete/SSE/export
│   │       ├── models.py       # library, overview, inspect, predict, import
│   │       └── cnn.py          # CNN status, models, tensor inspection
│   └── workers/
│       ├── legacy_service.py   # Persistent Python 2.7 inspection service
│       └── train_worker.py     # One-shot Python 2.7 training worker
├── frontend/
│   └── src/
│       ├── api/client.ts       # Typed API client + SSE
│       ├── components/         # Layout, UI, charts, visuals, editors
│       ├── lib/                # config, format, colors
│       ├── pages/              # Ten application sections
│       ├── hooks.ts            # useApi, useDebounced, useExperimentStream
│       ├── types.ts            # Shared TypeScript types
│       ├── App.tsx             # Routes
│       └── main.tsx            # Entry point
├── docs/                       # This documentation
├── .neuralab/                  # Runtime data (gitignored)
│   ├── neuralab.db
│   └── artifacts/
├── .runtime/                   # Python 2.7 + Theano cache (gitignored)
├── .venv/                      # Python 3 backend venv (gitignored)
└── scripts/                    # setup / run helpers
```

---

## Backend

### FastAPI application

`backend/app/main.py` creates the app, registers the routers, installs CORS, and
serves the built frontend from `frontend/dist` when it exists. In development,
run Vite separately; in production, `npm run build` and start Uvicorn, which then
serves the SPA and the API from one origin.

### Persistence

SQLite is used through Python's standard `sqlite3` module — no ORM.

Tables:

* `experiments` — id, name, implementation, config JSON, status, progress,
  epoch counters, metrics JSON, summary JSON, error, model id, timestamps.
* `events` — append-only log of worker events (status, epoch, error, …).
* `models` — id, name, implementation, architecture JSON, metadata JSON,
  artifact path, format, size, source experiment.
* `architectures` — saved architecture editor documents.

Artifacts are JSON files under `.neuralab/artifacts/`. Checkpoints and the final
model are registered as separate model rows.

### Validation and dimension resolution

`backend/app/validation.py` is the single source of truth for whether an
architecture can be executed by a given original module. It resolves:

* feedforward layer sizes and parameter counts;
* CNN input/output shapes through convolution and pooling arithmetic;
* softmax compatibility;
* cost/activation constraints (`network.py` = quadratic + sigmoid;
  `network2.py` = quadratic or cross-entropy + sigmoid;
  `network3.py` = sigmoid/tanh/ReLU layers + softmax final layer).

The frontend never computes execution eligibility itself; it displays the
backend's `resolved` result and errors.

### Training supervisor (`jobs.py`)

Each experiment runs in a daemon thread. The supervisor:

1. Writes the configuration JSON to a new `train_worker.py` process on stdin.
2. Reads JSON-line events from stdout.
3. Persists every event in SQLite.
4. Appends epoch metric rows to the experiment.
5. Registers checkpoints and the final artifact as models.
6. Marks the experiment completed, failed or cancelled.
7. Keeps a bounded stderr tail for diagnostics.

Cancellation terminates the worker process and records a `cancelled` status.

### SSE stream

`GET /api/experiments/{id}/events` streams persisted and live events as
Server-Sent Events. The frontend also polls the experiment record every three
seconds so a dropped SSE connection does not freeze the dashboard.

### Inspection service (`legacy_service.py`)

A single persistent Python 2.7 process is started on demand. It reads one JSON
request per line from stdin and writes one JSON response per line to stdout. All
original `print` output is redirected to stderr so the protocol stays clean.

Actions:

* `ping` — versions and module paths.
* `dataset_summary`, `dataset_samples` — MNIST via the original loader.
* `overview`, `inspect`, `predict` — feedforward and CNN.

The service caches loaded models and compiled CNN graphs to keep inspection
responsive.

---

## Python 2.7 workers

### `legacy_service.py`

* Imports `network`, `network2`, `mnist_loader` and, on demand, `network3`.
* Loads artifacts without altering them.
* Uses original `feedforward`, `backprop`, `total_cost`, `accuracy`, `cost`.
* Captures intermediate values through temporary wrappers (restored in
  `finally` blocks).
* Sanitises NaN/Infinity to `null` so the protocol remains strict JSON.

### `train_worker.py`

* Reads a single configuration object from stdin.
* Builds the selected original `Network`.
* Runs the original `SGD` loop.
* Parses original monitor output where the module has no structured API
  (`network.py` test accuracy, `network3.py` validation/test accuracy).
* Emits `meta`, `epoch`, `checkpoint`, `done` and `error` events.
* Saves the artifact in the original format where one exists.

---

## Frontend

### Stack

React 19, React Router 7, Vite 6, TypeScript, Recharts, lucide-react. Styling is
a custom dark CSS system in `src/styles.css`.

### Data flow

`src/api/client.ts` wraps `fetch` and provides:

* typed request helpers with error payloads;
* SSE subscription;
* download/export URLs.

`src/hooks.ts` provides:

* `useApi` — load + reload + error/loading state;
* `useDebounced` — debounce editor validation;
* `useExperimentStream` — initial fetch, SSE merge, periodic refresh, cancel.

### Pages

| Route | Page | Purpose |
| --- | --- | --- |
| `/` | Overview | Landing dashboard, runtime status, recent runs. |
| `/playground` | Playground | Configure and launch an experiment. |
| `/network-editor` | Network Editor | Design and validate architectures, save presets. |
| `/training` | Training | Live run dashboard and run history. |
| `/cnn-explorer` | CNN Explorer | Per-layer conv/pool/activation tensors. |
| `/inspector` | Weights & Biases | Parameters, histograms, gradients, comparison. |
| `/datasets` | Datasets | Real MNIST samples and label distributions. |
| `/models` | Models | Artifact library, import, download, compare. |
| `/experiments` | Experiments | Archive, comparison, export, clone. |
| `/settings` | Settings | Runtime diagnostics, limitations, storage. |

All values rendered by these pages come from API responses. There are no
hard-coded metrics, fake charts or decorative controls that imply an unsupported
capability.

---

## Runtime configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEURALAB_DATA_DIR` | `.neuralab` | SQLite DB and artifacts. |
| `NEURALAB_PYTHON27` | `.runtime/python27/python.exe` | Python 2.7 interpreter. |
| `NEURALAB_THEANO_FLAGS` | `device=cpu,floatX=float32,cxx=,compiledir=<repo>/.runtime/theano-cache` | Theano mode (forward slashes, because Theano treats backslashes as escapes). |

The Python 3 backend dependencies are pinned in `requirements-backend.txt`. The
Python 2.7 worker dependencies are pinned in `requirements-legacy.txt` and
installed into `.runtime/python27` by the setup script. The upstream
`requirements.txt` is left untouched.

---

## Design constraints

1. **Source immutability.** `src/` is never edited. The adapter imports it.
2. **No reimplementation.** The browser never computes a gradient, activation or
   convolution. It renders what the backend returns.
3. **Honest provenance.** Derived metrics are labelled. Missing metrics are
   absent, not zero.
4. **Explicit failure.** Unsupported architectures are rejected by validation,
   not silently approximated.
5. **Local-first.** No cloud services, no telemetry, no external model calls.
