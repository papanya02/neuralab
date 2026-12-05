# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Neural Lab desktop build.

Run from the repository root:
    pyinstaller --noconfirm --clean packaging/NeuralLab.spec
"""
import sys
import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
DIST = ROOT / "frontend" / "dist"
PY27 = ROOT / ".runtime" / "python27"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
PY27_SKIP_DIRS = SKIP_DIRS | {"Doc", "Tools", "include", "libs", "tcl"}


def collect_tree(source: Path, destination: str, suffixes=None, skip_dirs=SKIP_DIRS):
    items = []
    for path in source.rglob("*"):
        if path.is_dir():
            continue
        parts = path.relative_to(source).parts
        if any(part in skip_dirs for part in parts):
            continue
        if path.name.endswith(".pyc") or path.name.endswith(".pyo"):
            continue
        if suffixes and path.suffix.lower() not in suffixes:
            continue
        if path.name == "python-2.7.18.amd64.msi":
            continue
        target = Path(destination) / path.relative_to(source).parent
        items.append((str(path), str(target)))
    return items


if not (ROOT / "src" / "network.py").exists():
    raise SystemExit("src/ is missing; run the build from the repository root")
if not (DIST / "index.html").exists():
    raise SystemExit("frontend/dist is missing; run `npm run build` in frontend/")
if not (PY27 / "python.exe").exists():
    raise SystemExit(".runtime/python27 is missing; run scripts/setup.ps1 first")

datas = []
datas += collect_tree(ROOT / "src", "src", suffixes={".py"})
datas += collect_tree(ROOT / "backend" / "workers", "backend/workers", suffixes={".py"})
datas += collect_tree(ROOT / "data", "data", suffixes={".gz"})
datas += collect_tree(DIST, "frontend/dist")
datas += collect_tree(PY27, "python27", skip_dirs=PY27_SKIP_DIRS)
datas += collect_data_files("webview")

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
]
try:
    hiddenimports += collect_submodules("webview")
except Exception:
    pass

icon_path = ROOT / "packaging" / "icon.ico"

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest"],
    noarchive=False,
)

# PyInstaller reclassifies the bundled Python 2.7 tree as binaries and hoists
# their DLL dependencies to the bundle root. Those copies (notably sqlite3.dll)
# can shadow the host Python 3 DLLs and break the backend at startup. The
# Python 2.7 worker runs as a subprocess from its own directory, so it keeps its
# copies under python27/. Remove only the hoisted root-level duplicates.
a.binaries = [
    item
    for item in a.binaries
    if not ("\\python27\\" in item[1] and "\\" not in item[0])
]

# Ensure the bundle root keeps the host's real sqlite3.dll for Python 3.
# sysconfig inside a venv points at the venv, so use the base interpreter.
host_sqlite3 = next(
    (
        candidate
        for candidate in (
            Path(sys.base_prefix) / "DLLs" / "sqlite3.dll",
            Path(sysconfig.get_paths()["platstdlib"]) / "sqlite3.dll",
        )
        if candidate.exists()
    ),
    None,
)
if host_sqlite3 is not None:
    a.binaries = [item for item in a.binaries if item[0].lower() != "sqlite3.dll"]
    a.binaries.append(("sqlite3.dll", str(host_sqlite3), "BINARY"))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="NeuralLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="NeuralLab",
)
