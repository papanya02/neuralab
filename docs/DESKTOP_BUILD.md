# Desktop build (Windows)

Neural Lab can be packaged as a self-contained Windows application. The result is
a folder with `NeuralLab.exe`, a bundled Python 3 runtime, the original Python 2.7
runtime, the unmodified `src/` modules, MNIST and the built frontend.

## Prerequisites

1. Run `scripts/setup.ps1` once. It creates `.venv`, installs the Python 2.7
   runtime into `.runtime/python27`, and installs the Legacy dependencies.
2. Node.js 20+ for the frontend build.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1
```

With a ZIP archive for GitHub Releases:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1 -Zip
```

Output:

```text
dist\NeuralLab\NeuralLab.exe
dist\NeuralLab-win64.zip
```

Useful flags:

* `-SkipInstall` — do not reinstall Python build dependencies.
* `-SkipFrontend` — reuse the existing `frontend\dist`.
* `-Zip` — create `dist\NeuralLab-win64.zip`.

## What gets bundled

* `src/*.py` — original Nielsen modules, unchanged;
* `data/mnist.pkl.gz`;
* `backend/workers/*.py`;
* `frontend/dist/**`;
* `.runtime/python27/**` — copied into `python27/`;
* `launcher.py` — starts the backend and opens the UI.

## Runtime data

The packaged application is read-only in its install directory. Writable state
goes to:

```text
%LOCALAPPDATA%\NeuralLab\
  neuralab.db
  artifacts\
  exports\
  theano-cache\
  logs\launcher.log
```

The launcher sets `NEURALAB_DATA_DIR`, `NEURALAB_RESOURCE_ROOT`,
`NEURALAB_PYTHON27` and `NEURALAB_THEANO_FLAGS` before importing the backend.
The Settings page shows the resolved paths for the current user.

## Testing the build

Run on a clean Windows machine or a fresh user account that has no development
environment:

1. Start `NeuralLab.exe`; the window opens on `http://127.0.0.1:<free port>`.
2. Confirm Settings reports Python 2.7, `src/`, MNIST and the data directory.
3. Run a short `network2.py` training job and a small CNN job.
4. Close the window; verify that no `python.exe` processes remain.
5. Verify that `%LOCALAPPDATA%\NeuralLab` was created and the install directory
   stayed unchanged.

Smoke test without the UI:

```powershell
.\dist\NeuralLab\NeuralLab.exe --smoke-test
```

## Installer (optional)

The ZIP is enough to distribute. For a Start Menu shortcut and uninstaller, add
an Inno Setup script that installs per-user into
`%LOCALAPPDATA%\Programs\NeuralLab` and keeps data in `%LOCALAPPDATA%\NeuralLab`.

## Limitations

* Windows-only; the bundled Python 2.7 and Theano build are Windows binaries.
* The package is large (Python 2.7 + NumPy/SciPy/Theano + Python 3 + MNIST).
* An unsigned executable triggers SmartScreen warnings.
* `pywebview` uses the Microsoft Edge WebView2 runtime. It is present on
  Windows 10/11 by default; otherwise the launcher falls back to the browser.
* GitHub Pages cannot host this application. Distribute builds through GitHub
  Releases.
