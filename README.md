# Code samples for "Neural Networks and Deep Learning"

This repository contains code samples for my book on ["Neural Networks
and Deep Learning"](http://neuralnetworksanddeeplearning.com).

The code is written for Python 2.6 or 2.7. There is a version for 
Python 3.8-3.10 [here](https://github.com/unexploredtest/neural-networks-and-deep-learning). 
I will not be updating the current repository for Python 3 compatibility.

The program `src/network3.py` uses version 0.6 or 0.7 of the Theano
library.  It needs modification for compatibility with later versions
of the library.  I will not be making such modifications.

As the code is written to accompany the book, I don't intend to add
new features. However, bug reports are welcome, and you should feel
free to fork and modify the code.

## License

MIT License

Copyright (c) 2012-2022 Michael Nielsen

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

---

# Neural Lab

Neural Lab is a local, full-stack application built around the **unmodified**
implementations in `src/`. It exposes the original `network.py`, `network2.py`
and `network3.py` through a FastAPI backend and a React interface, without
reimplementing any learning algorithm.

The original source files are the computational source of truth:

* training runs the original `SGD` loops in native Python 2.7;
* predictions, gradients, activations and CNN tensors come from the original
  modules;
* metrics that the original code does not report are marked as derived or left
  absent — they are never fabricated.

## Features

* **Overview** — runtime status and recent activity.
* **Playground** — configure, validate and launch feedforward or CNN experiments.
* **Network Editor** — design architectures, resolve dimensions, save presets.
* **Training** — live metrics, charts, event log and cancellation.
* **CNN Explorer** — per-layer convolution, pooling and activation tensors.
* **Weights & Biases** — real parameters, histograms, gradients and comparison.
* **Datasets** — browse the real MNIST splits through the original loader.
* **Models** — artifact library, import, download and comparison.
* **Experiments** — archive, export, compare and clone configurations.
* **Settings** — runtime diagnostics, provenance and known limitations.

## Requirements

* Windows with PowerShell (the validated environment).
* Python 2.7.18 at `.runtime/python27` for the Legacy worker.
* Python 3.10+ for the backend (validated on 3.12).
* Node.js 20+ for the frontend.

The Python 2.7 worker uses NumPy 1.13.3, SciPy 1.2.3, six 1.17.0 and Theano 0.7.0
(`requirements-legacy.txt`). The backend uses FastAPI, Starlette, Uvicorn and
Pydantic (`requirements-backend.txt`).

## Setup

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

If Python 2.7 is missing, the script prints the exact installation steps. It
never edits `src/`.

## Run

Production-style (single origin, serves the built SPA):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run.ps1
# http://127.0.0.1:8000
```

Development (Vite dev server + backend auto-reload):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
# http://127.0.0.1:5173
```

## Tests

```powershell
powershell -ExecutionPolicy Bypass -File scripts/test.ps1
```

The numerical tests execute the original Python 2.7 modules directly and compare
their outputs with the adapter. Set `NEURALAB_SLOW_TESTS=1` to include the CNN
graph compilation test.

For a full training + inspection workflow against a temporary data directory:

```powershell
.venv\Scripts\python.exe scripts/e2e_check.py
```

## Documentation

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
* [`docs/LEGACY_INTEGRATION_MAP.md`](docs/LEGACY_INTEGRATION_MAP.md)
* [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md)
* [`docs/IMPLEMENTATION_ROADMAP.md`](docs/IMPLEMENTATION_ROADMAP.md)
* [`docs/DESKTOP_BUILD.md`](docs/DESKTOP_BUILD.md)

## Desktop build

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1 -Zip
```

Produces `dist\NeuralLab\NeuralLab.exe` and `dist\NeuralLab-win64.zip`. See
[`docs/DESKTOP_BUILD.md`](docs/DESKTOP_BUILD.md) for details.

## Important limitations

* Theano runs on its CPU pure-Python VM (`cxx=`); full-MNIST CNN training is slow.
* `network3.SGD` exposes no per-epoch training loss; the UI does not invent one.
* `network.py` has no monitors; its training/validation metrics are labelled
  derived.
* No GPU execution, no training resume, no custom datasets.
* `src/` is never modified.
