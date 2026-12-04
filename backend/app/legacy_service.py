"""Client for the persistent Python 2.7 Legacy inspection service."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from typing import Any

from .config import (
    LEGACY_SRC,
    PYTHON27,
    SERVICE_SCRIPT,
    python27_available,
    worker_env,
)


class LegacyRuntimeError(RuntimeError):
    pass


class LegacyServiceError(RuntimeError):
    def __init__(self, message: str, *, traceback_text: str | None = None):
        super().__init__(message)
        self.traceback_text = traceback_text


class LegacyService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._start_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._messages: queue.Queue[dict] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=120)
        self._request_id = 0
        self._started_at: float | None = None

    # -- process lifecycle -------------------------------------------------
    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _spawn(self) -> None:
        if not python27_available():
            raise LegacyRuntimeError(
                "The Python 2.7 Legacy runtime is not installed. "
                "Run scripts/setup.ps1 to install .runtime/python27."
            )
        if not SERVICE_SCRIPT.exists():
            raise LegacyRuntimeError(f"Legacy service script missing: {SERVICE_SCRIPT}")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [str(PYTHON27), str(SERVICE_SCRIPT)],
            cwd=str(LEGACY_SRC),
            env=worker_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        self._proc = proc
        self._messages = queue.Queue()
        self._stderr_tail.clear()
        self._started_at = time.time()

        def read_stdout() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except Exception:
                    self._stderr_tail.append(f"stdout: {line[:500]}")
                    continue
                self._messages.put(payload)
            self._messages.put({"type": "__eof__"})

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                self._stderr_tail.append(line.rstrip())

        threading.Thread(target=read_stdout, name="legacy-stdout", daemon=True).start()
        threading.Thread(target=read_stderr, name="legacy-stderr", daemon=True).start()

        try:
            ready = self._messages.get(timeout=20)
        except queue.Empty as exc:
            self.stop()
            raise LegacyRuntimeError(
                "The Legacy service did not become ready. "
                + "\n".join(list(self._stderr_tail)[-20:])
            ) from exc
        if ready.get("type") != "ready":
            self.stop()
            raise LegacyRuntimeError(f"Unexpected Legacy service handshake: {ready}")

    def ensure_started(self) -> None:
        if self.running:
            return
        with self._start_lock:
            if self.running:
                return
            self._spawn()

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

    # -- request/response --------------------------------------------------
    def request(self, action: str, timeout: float = 120.0, retry: bool = True, **payload: Any) -> dict:
        with self._lock:
            self.ensure_started()
            assert self._proc is not None and self._proc.stdin is not None
            self._request_id += 1
            request_id = self._request_id
            message = {"request_id": request_id, "action": action}
            message.update(payload)
            try:
                self._proc.stdin.write(json.dumps(message) + "\n")
                self._proc.stdin.flush()
            except Exception as exc:
                self.stop()
                if retry:
                    return self.request(action, timeout=timeout, retry=False, **payload)
                raise LegacyRuntimeError(f"Could not write to Legacy service: {exc}") from exc

            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LegacyServiceError(
                        f"Legacy service timed out after {timeout:.0f}s while running '{action}'.",
                        traceback_text="\n".join(list(self._stderr_tail)[-30:]),
                    )
                try:
                    response = self._messages.get(timeout=remaining)
                except queue.Empty:
                    continue
                if response.get("type") == "__eof__":
                    tail = "\n".join(list(self._stderr_tail)[-30:])
                    self.stop()
                    if retry:
                        return self.request(action, timeout=timeout, retry=False, **payload)
                    raise LegacyRuntimeError(
                        f"The Legacy service exited while running '{action}'.\n{tail}"
                    )
                if response.get("request_id") != request_id:
                    continue
                if not response.get("ok"):
                    raise LegacyServiceError(
                        response.get("error", "Legacy service error"),
                        traceback_text=response.get("traceback"),
                    )
                return response

    # -- convenience methods ----------------------------------------------
    def ping(self) -> dict:
        return self.request("ping", timeout=20)

    def cnn_status(self) -> dict:
        response = self.request("cnn_status", timeout=60)
        return response.get("status", {})

    def dataset_summary(self) -> dict:
        return self.request("dataset_summary", timeout=60)["dataset"]

    def dataset_samples(self, split: str, offset: int, limit: int) -> dict:
        return self.request(
            "dataset_samples", split=split, offset=offset, limit=limit, timeout=30
        )["data"]

    def model_overview(self, model: dict, layer: int | None = None, include_values: bool = True) -> dict:
        return self.request(
            "model_overview",
            model=model,
            layer=layer,
            include_values=include_values,
            timeout=120,
        )["overview"]

    def inspect_model(
        self,
        model: dict,
        *,
        split: str = "test",
        index: int = 0,
        layer: int | None = None,
        include_values: bool = True,
        include_gradients: bool = True,
        include_activations: bool = True,
    ) -> dict:
        return self.request(
            "inspect_model",
            model=model,
            split=split,
            index=index,
            layer=layer,
            include_values=include_values,
            include_gradients=include_gradients,
            include_activations=include_activations,
            timeout=180,
        )["inspection"]

    def predict(self, model: dict, *, split: str = "test", index: int = 0) -> dict:
        return self.request(
            "predict", model=model, split=split, index=index, timeout=120
        )

    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)


_service: LegacyService | None = None


def get_service() -> LegacyService:
    global _service
    if _service is None:
        _service = LegacyService()
    return _service
