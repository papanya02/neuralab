"""Neural Lab desktop launcher.

Starts the FastAPI backend on a free loopback port and opens the UI in a native
window (pywebview) or the default browser. When frozen by PyInstaller, read-only
resources come from the bundle and writable state goes to
``%LOCALAPPDATA%\\NeuralLab``.

Usage:
    python launcher.py                 # window, falls back to the browser
    python launcher.py --browser       # always use the default browser
    python launcher.py --smoke-test    # start, probe /api/health, stop
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "Neural Lab"


def _resource_root() -> Path:
    env = os.environ.get("NEURALAB_RESOURCE_ROOT")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent


def _default_data_dir(resource_root: Path) -> Path:
    env = os.environ.get("NEURALAB_DATA_DIR")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        return Path(base) / "NeuralLab"
    return resource_root / ".neuralab"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _configure() -> tuple[Path, Path, int]:
    """Set environment variables before backend.config is imported."""
    resource_root = _resource_root()
    data_dir = _default_data_dir(resource_root)
    data_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NEURALAB_RESOURCE_ROOT"] = str(resource_root)
    os.environ["NEURALAB_DATA_DIR"] = str(data_dir)

    python27 = resource_root / "python27" / "python.exe"
    os.environ.setdefault("NEURALAB_PYTHON27", str(python27))

    theano_cache = data_dir / "theano-cache"
    os.environ.setdefault(
        "NEURALAB_THEANO_FLAGS",
        "device=cpu,floatX=float32,cxx=,compiledir=" + theano_cache.as_posix(),
    )

    port = int(os.environ.get("NEURALAB_PORT") or _free_port())
    return resource_root, data_dir, port


def _setup_logging(data_dir: Path) -> None:
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(log_dir / "launcher.log", encoding="utf-8")
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


def _say(message: str) -> None:
    if sys.stdout is not None:
        print(message)


def _fatal(message: str) -> None:
    logging.exception(message)
    if os.name == "nt" and getattr(sys, "frozen", False):
        try:
            ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x10)
            return
        except Exception:
            pass
    print(message, file=sys.stderr or sys.stdout)


def _wait_for_health(url: str, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - retried until the deadline
            last_error = exc
        time.sleep(0.35)
    raise RuntimeError(f"Backend did not become ready: {last_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--browser", action="store_true", help="Use the default browser")
    parser.add_argument("--smoke-test", action="store_true", help="Start, probe and stop")
    args = parser.parse_args(argv)

    try:
        resource_root, data_dir, port = _configure()
        _setup_logging(data_dir)
        sys.path.insert(0, str(resource_root))

        required = [resource_root / "src" / "network.py", resource_root / "frontend" / "dist" / "index.html"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError("Neural Lab bundle is incomplete. Missing:\n" + "\n".join(missing))

        from backend.app.main import app  # imported after env is configured
        import uvicorn

        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="neuralab-uvicorn", daemon=True)
        thread.start()

        url = f"http://127.0.0.1:{port}"
        _wait_for_health(url + "/api/health")
        logging.info("Neural Lab ready at %s", url)

        if args.smoke_test:
            _say(f"OK {url}")
            server.should_exit = True
            thread.join(timeout=15)
            return 0

        if not args.browser:
            try:
                import webview

                webview.create_window(
                    APP_NAME,
                    url,
                    width=1440,
                    height=920,
                    min_size=(1100, 700),
                    background_color="#0a0b0d",
                )
                webview.start()
                server.should_exit = True
                thread.join(timeout=15)
                return 0
            except ImportError:
                logging.warning("pywebview is not installed; opening the default browser")

        webbrowser.open(url)
        _say(f"Neural Lab is running at {url}. Press Ctrl+C to stop.")
        try:
            while thread.is_alive():
                thread.join(timeout=1)
        except KeyboardInterrupt:
            pass
        finally:
            server.should_exit = True
            thread.join(timeout=15)
        return 0
    except Exception as exc:  # noqa: BLE001 - desktop entry point
        _fatal(f"Neural Lab failed to start:\n\n{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
