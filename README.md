<div align="center">

# Neural Lab

**A hands-on laboratory for Michael Nielsen's original neural networks.**

Configure a network, train it on 70,000 handwritten digits, watch every epoch,
then open the weights, gradients and feature maps behind a prediction.
Everything runs on your machine, and every number is produced by the book's
unmodified Python 2.7 code.

[![Download for Windows](https://img.shields.io/badge/Download-Windows%20build-2ea44f?style=for-the-badge&logo=github)](https://github.com/papanya02/neuralab/releases/latest)
[![Engine: Python 2.7](https://img.shields.io/badge/engine-Python%202.7-3776AB?style=flat-square&logo=python&logoColor=white)](#how-it-works)
[![Backend: FastAPI](https://img.shields.io/badge/backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#how-it-works)
[![Frontend: React](https://img.shields.io/badge/frontend-React%2019-61DAFB?style=flat-square&logo=react&logoColor=black)](#how-it-works)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](#license)

[What is it?](#what-is-neural-lab) &middot; [Tour](#take-the-tour) &middot;
[How networks learn](#how-the-networks-learn) &middot;
[Your first run](#your-first-run) &middot;
[Examples](#example-experiments) &middot;
[How it works](#how-it-works) &middot;
[Glossary](#new-to-neural-networks-a-glossary)

</div>

![Neural Lab overview](docs/screenshots/overview.png)

## What is Neural Lab?

A neural network learns by example. You show it an image, it makes a guess,
you measure how wrong the guess was, and you slightly adjust the thousands of
numbers inside it. Repeat that a few thousand times and it starts recognising
handwritten digits.

Neural Lab turns that loop into something you can watch and touch. It is a
desktop application around the code from the book
[*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com):
choose a network, press **Start training**, and follow the real numbers as they
arrive. When a run finishes, open the model and inspect the weights, gradients
and feature maps that produced each prediction.

* **Real code, not a reimplementation.** `src/network.py`, `src/network2.py`
  and `src/network3.py` are imported and executed as-is under Python 2.7.
* **Real data.** MNIST is loaded by the original `mnist_loader.py`.
* **Honest numbers.** If the original code does not compute something, the UI
  labels it as derived or says it is unavailable. Nothing is invented for
  display.
* **Local and private.** No account, no cloud, no telemetry. Models, metrics
  and logs stay on your machine.

It is for readers of the book who want to see the algorithms in action,
students who learn better by poking at real numbers, and anyone curious about
what is actually inside a trained network.

## Take the tour

### 1. Start from real data

![MNIST browser](docs/screenshots/datasets.png)

MNIST is a collection of 70,000 handwritten digits: 50,000 for training, 10,000
for validation and 10,000 for testing. Every image is 28&times;28 pixels, which
the network sees as 784 numbers between 0 and 1. The browser above is reading
the original `data/mnist.pkl.gz` through `src/mnist_loader.py` - there is no
re-encoded or synthetic copy in the app.

### 2. Describe the network

![Playground](docs/screenshots/playground.png)

The **Playground** is where an experiment starts. Pick one of the book's
architectures or build your own layer stack, then choose a dataset subset and
the optimization settings. The panel on the right validates the configuration
against the selected original module before anything runs, so impossible
combinations are caught early.

The editor is the same idea with more room: drag in layers, see the resolved
dimensions and parameter count, and save the result as a preset.

![Network editor](docs/screenshots/network-editor.png)

### 3. Watch it learn

![Training dashboard](docs/screenshots/training.png)

Press **Start training** and the backend launches a Python 2.7 worker that runs
the original `SGD` loop. Metrics stream back over Server-Sent Events and land in
the live dashboard: cost, training accuracy, validation accuracy and the final
test score. You can follow the progress epoch by epoch, read the event log,
export the metrics, or cancel the run.

The screenshot shows the default demo: 1,000 training images, 3 epochs and a
500-image test set. It reaches **84.4%** test accuracy in about **7 seconds** on
a normal laptop. Full MNIST training uses the same path - it just takes longer.

### 4. Open the black box

![Weights and biases](docs/screenshots/weights-and-biases.png)

**Weights & Biases** loads the artifact that the run actually saved. Every
histogram, minimum, maximum and norm is computed from the stored parameters.
Switch to **Sample inspection** to send a single digit through the trained
network and see the activations and gradients for each layer, or compare two
models side by side.

### 5. Follow an image through a CNN

![CNN explorer](docs/screenshots/cnn-explorer.png)

**CNN Explorer** loads a `network3` artifact and exposes the tensors from the
original Theano graph: the input image, the softmax probabilities, the
convolution and pooling outputs, the learned filters and their gradients. The
screenshot deliberately shows a tiny one-epoch model that misclassifies a 7 as
a 4 - the point is that you can see exactly which probabilities and feature maps
led to that mistake. Train the CNN longer and the same view becomes a tour of
what the filters have learned.

## What each screen does

| Screen | What you can do there |
| --- | --- |
| **Overview** | See the workspace at a glance: legacy runtime status, recent runs, best accuracy, quick actions. |
| **Playground** | Configure an architecture, dataset subset and optimization settings, validate them, and launch a run. |
| **Network Editor** | Design a feedforward or CNN architecture, resolve its dimensions, and save it as a preset. |
| **Training** | Follow live and past runs: metrics, charts, event log, cancellation, export. |
| **CNN Explorer** | Inspect convolution, pooling, activation and softmax tensors for a saved CNN model. |
| **Weights & Biases** | Explore real weights, biases, gradients and activations; predict single samples; compare models. |
| **Datasets** | Browse the real MNIST splits through the original loader. |
| **Models** | Manage saved artifacts: inspect, download, import and compare. |
| **Experiments** | Browse the full history, compare runs, clone configurations and export results. |
| **Settings** | Check runtime diagnostics, provenance and the app's known limitations. |

## How the networks learn

You do not need a maths background to use Neural Lab, but a few ideas make the
screens much easier to read.

### One neuron

A neuron takes several inputs, multiplies each by a **weight**, adds a **bias**,
and passes the result through an **activation function** such as a sigmoid. The
sigmoid squashes any value into a range between 0 and 1, so the output behaves
like a confidence score. A layer is just a group of these neurons, and a network
is a stack of layers.

### Learning is correcting mistakes

1. **Forward pass.** An image goes in; the network produces ten scores, one for
   each digit.
2. **Cost.** A cost function compares those scores with the correct answer and
   produces one number that says how wrong the prediction was.
3. **Backpropagation.** The error is propagated backwards through the layers to
   work out how much each weight contributed to it.
4. **Gradient descent.** Every weight is nudged a little in the direction that
   reduces the cost. The size of the nudge is controlled by the **learning
   rate**.
5. **Repeat.** One pass over the training set is an **epoch**. The network sees
   the data many times, in small **mini-batches**, and gradually improves.

```
 28x28 pixels --> 784 inputs --> hidden layers --> 10 scores --> "this is a 7"
                                      ^                              |
                                      |      compare with the        |
                                      |      correct answer          |
                                      +---- backpropagation <--------+
                                            update every weight
```

### What the charts mean

* **Training cost** falls as the network fits the training images.
* **Validation cost and accuracy** show how well it generalises to images it
  has not seen. If training accuracy keeps rising while validation accuracy
  stalls or drops, the network is **overfitting**.
* The **test accuracy** is measured once on a held-out split and is the number
  you should trust.

### What a CNN adds

A convolutional network does not connect every pixel to every neuron. It slides
small learnable **filters** across the image, which lets it detect local
patterns such as edges and strokes. **Pooling** then shrinks the result and
keeps the strongest responses. The CNN Explorer shows those intermediate
tensors for a single image, which makes the whole pipeline much less abstract.

## Your first run

1. **Install the app.** Download `NeuralLab-Setup.exe` from
   [Releases](https://github.com/papanya02/neuralab/releases/latest) and run it.
   The installer lets you choose English or Russian, installs per user (no
   administrator rights needed), creates a Start Menu shortcut and can launch
   the app when it finishes. The portable ZIP works too: unpack it and run
   `NeuralLab.exe`.
2. **Open Playground** and choose the **Network2 &middot; 30 hidden** preset.
   That is 784 inputs, one hidden layer of 30 neurons and 10 outputs.
3. **Keep the defaults.** 1,000 training images, 500 validation images, 500
   test images, 3 epochs, mini-batch 10, learning rate 0.5. The validation panel
   should say **Ready to execute**.
4. **Press Start training.** The run finishes in a few seconds.
5. **Open Training**, select the run and look at the cost and accuracy charts.
   The default configuration reaches about **84%** test accuracy.
6. **Press Inspect model** to open the trained weights and gradients, or open
   **Models** to download the JSON artifact.
7. **Try a CNN.** Choose the **CNN &middot; Conv 20x5 + FC 100** preset, click
   **200 train** to keep it quick, and run one epoch. Then open **CNN Explorer**
   and step through the tensors. Pure-Python Theano is slow, so start small.

> Every run is independent. To repeat an experiment with one changed setting,
> clone it from **Experiments** instead of rebuilding the configuration by hand.

## Example experiments

| Try this | Where | What to look for |
| --- | --- | --- |
| **Reproduce the book's baseline** | Playground &rarr; Network2 &middot; 30 hidden | 784&ndash;30&ndash;10 with cross-entropy cost. The default 1,000-image subset reaches ~84% test accuracy; train on all 50,000 for a stronger model. |
| **Compare two cost functions** | Playground + Experiments | Run the same architecture with quadratic and cross-entropy cost. Cross-entropy usually drops faster and ends more accurate. |
| **See overfitting happen** | Playground &rarr; set 5,000 training images, 15 epochs | Training accuracy keeps climbing while validation accuracy flattens or falls. |
| **Understand a mistake** | CNN Explorer &rarr; choose a sample the model got wrong | Read the softmax probabilities and the convolution/pooling maps behind the wrong answer. |
| **See what a filter detects** | CNN Explorer &rarr; learned filters | After enough training, the first convolution layer's filters become small edge and stroke detectors. |
| **Compare saved models** | Models &rarr; select two &rarr; Compare | Parameter counts, test accuracy and architecture differences side by side. |
| **Export the real artifact** | Models &rarr; Download | The exact JSON produced by the original implementation, not a rebuilt copy. |

These are starting points, not canned demos - the numbers you see are produced
by your runs on your machine.

## New to neural networks? A glossary

| Term | In plain words |
| --- | --- |
| **Neuron** | A tiny unit that combines inputs and produces one output. |
| **Weight** | How strongly one input influences a neuron. Learned during training. |
| **Bias** | A constant added to a neuron's input that shifts when it activates. |
| **Activation** | The function that turns a neuron's raw sum into its output. Sigmoid is the book's default. |
| **Layer** | A group of neurons that process the previous layer's outputs. |
| **Epoch** | One full pass over the training data. |
| **Mini-batch** | A small group of examples processed together before one weight update. |
| **Learning rate (&eta;)** | How big each weight update is. Too small is slow; too large can overshoot. |
| **Cost / loss** | A number that measures how wrong the current predictions are. Training tries to lower it. |
| **Backpropagation** | The algorithm that works out how much each weight contributed to the error. |
| **Gradient** | The direction and size in which a weight should change to reduce the cost. |
| **Regularization (L2)** | A penalty that discourages huge weights and helps the network generalise. |
| **Overfitting** | Memorising the training images instead of learning general patterns. |
| **CNN** | A convolutional neural network, which uses sliding filters to detect local patterns such as edges. |
| **Convolution** | Applying a small learnable filter across an image. |
| **Pooling** | Shrinking a feature map while keeping its strongest responses. |
| **Softmax** | Turns ten raw scores into ten probabilities that sum to 1. |

## How it works

```
+--------------------------------------------------------------+
|  React frontend (Vite + TypeScript)                          |
|  Overview - Playground - Training - CNN Explorer - ...       |
+-----------------------------+--------------------------------+
                              | HTTP / JSON / Server-Sent Events
+-----------------------------v--------------------------------+
|  FastAPI backend (Python 3.12)                               |
|  validation - job supervisor - SQLite - JSON artifacts       |
+-----------------------------+--------------------------------+
                              | JSON lines over stdin/stdout
+-----------------------------v--------------------------------+
|  Python 2.7 worker (2.7.18)                                  |
|  imports the UNMODIFIED src/ modules                         |
+--------------------------------------------------------------+
```

* **The React UI never does the maths.** It sends a configuration, renders what
  the backend returns, and streams events from the live run.
* **The FastAPI backend validates configurations** against the capabilities of
  the chosen original module, then starts one Python 2.7 worker per training
  run. A separate persistent worker handles inspection requests.
* **The worker imports `src/network.py`, `src/network2.py` or
  `src/network3.py` directly.** Training calls the original `SGD` loop;
  predictions, gradients, activations and CNN tensors come from the original
  classes.
* **History is persisted in SQLite** (runs, metric rows, events, saved
  architectures). Trained models are stored as JSON artifacts and registered in
  the model library.
* **Data lives outside the install directory.** In the packaged app everything
  writable goes to `%LOCALAPPDATA%\NeuralLab`; when running from source it goes
  to `.neuralab/`. The `src/` directory is treated as read-only and is never
  edited.

The Python 2.7 boundary is deliberate. The original repository is Python
2.6/2.7 code and `network3.py` needs Theano 0.6/0.7. Running it natively is the
only way to guarantee that the algorithms really are the book's algorithms.

## Download and install

Ready-to-run Windows builds are published on the
[Releases](https://github.com/papanya02/neuralab/releases/latest) page:

* **`NeuralLab-Setup.exe`** - the recommended installer. Standard Windows
  wizard with English and Russian language selection, per-user installation,
  Start Menu and optional desktop shortcuts, an uninstaller, and an option to
  launch the app at the end.
* **`NeuralLab-win64.zip`** - the portable build. Unpack it anywhere and run
  `NeuralLab.exe`.

**Requirements:** Windows 10 or 11, 64-bit, with Microsoft WebView2 (included
in current Windows versions). No account or cloud service is required, and the
app opens maximized with the dark interface shown above.

The executables are not code-signed, so Windows SmartScreen may warn on first
launch. Choose **More info &rarr; Run anyway** if you trust the source. User
data in `%LOCALAPPDATA%\NeuralLab` is kept when you uninstall the app.

## Run from source

**Requirements**

* Windows with PowerShell (the validated environment).
* Python 2.7.18 at `.runtime/python27` for the legacy worker.
* Python 3.10+ for the backend (validated on 3.12).
* Node.js 20+ for the frontend.

The Python 2.7 worker uses NumPy 1.13.3, SciPy 1.2.3, six 1.17.0 and Theano 0.7.0
(`requirements-legacy.txt`). The backend uses FastAPI, Starlette, Uvicorn and
Pydantic (`requirements-backend.txt`).

```powershell
# Install both Python environments and the frontend dependencies.
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# Production-style run: build the SPA and serve UI + API from one origin.
powershell -ExecutionPolicy Bypass -File scripts/run.ps1
# http://127.0.0.1:8000

# Development: Vite dev server + backend auto-reload.
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
# http://127.0.0.1:5173

# Tests, including numerical checks against the original Python 2.7 modules.
powershell -ExecutionPolicy Bypass -File scripts/test.ps1
```

Set `NEURALAB_SLOW_TESTS=1` to include the CNN graph compilation test. For a
full training + inspection workflow against a temporary data directory:

```powershell
.venv\Scripts\python.exe scripts/e2e_check.py
```

If Python 2.7 is missing, `setup.ps1` prints the exact installation steps. It
never edits `src/`.

## Limitations

* Theano runs on its CPU pure-Python VM (`cxx=`); full-MNIST CNN training is
  slow. Start with a small subset.
* `network3.SGD` exposes no per-epoch training loss; the UI does not invent one.
* `network.py` has no monitors; its training and validation metrics are labelled
  as derived.
* No GPU execution, no training resume and no custom datasets.
* `src/` is never modified.

## Documentation

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
* [`docs/LEGACY_INTEGRATION_MAP.md`](docs/LEGACY_INTEGRATION_MAP.md)
* [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md)
* [`docs/IMPLEMENTATION_ROADMAP.md`](docs/IMPLEMENTATION_ROADMAP.md)

## Credits

Neural Lab is built on the code and book
[*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com)
by **Michael Nielsen**. The original `src/` implementation is used unchanged.

Application, interface and desktop packaging by
**[Andrii Tyshkevych](https://github.com/papanya02)**.

## License

MIT License. The original code is Copyright &copy; 2012&ndash;2022 Michael
Nielsen.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
