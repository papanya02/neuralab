"""Background experiment execution and Legacy worker supervision."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from . import db
from .config import ARTIFACTS_DIR, LEGACY_SRC, PYTHON27, TRAIN_SCRIPT, worker_env
from .schemas import ExperimentCreate

TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _read_json(path: str | None) -> dict:
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._cancelled: set[str] = set()
        self._threads: dict[str, threading.Thread] = {}

    def start(self, experiment: dict, validation: dict) -> None:
        thread = threading.Thread(
            target=self._run,
            args=(experiment, validation),
            name=f"experiment-{experiment['id']}",
            daemon=True,
        )
        with self._lock:
            self._threads[experiment["id"]] = thread
        thread.start()

    def cancel(self, experiment_id: str) -> bool:
        with self._lock:
            self._cancelled.add(experiment_id)
            proc = self._procs.get(experiment_id)
        if proc is None:
            return False
        try:
            proc.terminate()
        except Exception:
            pass
        db.update_experiment(
            experiment_id,
            status="cancelled",
            finished_at=db.utcnow(),
            error="Cancelled by user.",
        )
        db.append_event(experiment_id, "cancelled", {"message": "Cancelled by user."})
        return True

    def is_running(self, experiment_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(experiment_id)
        return proc is not None and proc.poll() is None

    def _run(self, experiment: dict, validation: dict) -> None:
        experiment_id = experiment["id"]
        config = experiment["config"]
        artifact_path = ARTIFACTS_DIR / f"{experiment_id}.json"
        meta_path = ARTIFACTS_DIR / f"{experiment_id}.meta.json"
        checkpoint_template = str(ARTIFACTS_DIR / f"{experiment_id}.epoch-%d.json")

        worker_config = {
            "experiment_id": experiment_id,
            "seed": config["seed"],
            "architecture": config["architecture"],
            "dataset": config["dataset"],
            "training": config["training"],
            "resolved": validation.get("resolved", {}),
            "artifact_path": str(artifact_path),
            "meta_path": str(meta_path),
            "checkpoint_path_template": checkpoint_template,
        }

        db.update_experiment(
            experiment_id,
            status="running",
            started_at=db.utcnow(),
            progress=0.0,
            current_epoch=0,
        )
        db.append_event(
            experiment_id,
            "status",
            {"status": "running", "message": "Starting the original Legacy implementation."},
        )

        stderr_tail: deque[str] = deque(maxlen=120)
        terminal = {"done": False}

        if not PYTHON27.exists():
            self._fail(experiment_id, "Python 2.7 runtime not found at " + str(PYTHON27))
            return
        if not TRAIN_SCRIPT.exists():
            self._fail(experiment_id, "Training worker missing at " + str(TRAIN_SCRIPT))
            return

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [str(PYTHON27), str(TRAIN_SCRIPT)],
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
        except Exception as exc:
            self._fail(experiment_id, f"Could not start Legacy worker: {exc}")
            return

        with self._lock:
            self._procs[experiment_id] = proc

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip())

        threading.Thread(
            target=read_stderr, name=f"stderr-{experiment_id}", daemon=True
        ).start()

        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(worker_config))
            proc.stdin.close()
        except Exception as exc:
            self._fail(experiment_id, f"Could not send configuration to Legacy worker: {exc}")
            try:
                proc.terminate()
            except Exception:
                pass
            return

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    db.append_event(
                        experiment_id, "worker_output", {"message": line[:2000]}
                    )
                    continue
                self._handle_event(experiment, event, terminal, stderr_tail)
        except Exception as exc:
            db.append_event(
                experiment_id,
                "worker_error",
                {"message": f"Supervisor read failure: {exc}"},
            )
        finally:
            try:
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            with self._lock:
                self._procs.pop(experiment_id, None)
                cancelled = experiment_id in self._cancelled
                self._cancelled.discard(experiment_id)

        if not terminal["done"]:
            current = db.get_experiment(experiment_id)
            if cancelled or (current and current["status"] in TERMINAL_STATUSES):
                return
            tail = "\n".join(list(stderr_tail)[-25:])
            self._fail(
                experiment_id,
                "Legacy worker exited without a completion event."
                + (f"\n{tail}" if tail else ""),
            )

    def _handle_event(
        self,
        experiment: dict,
        event: dict,
        terminal: dict,
        stderr_tail: deque[str],
    ) -> None:
        experiment_id = experiment["id"]
        event_type = event.get("type", "unknown")
        db.append_event(experiment_id, event_type, event)

        if event_type == "status":
            db.update_experiment(
                experiment_id,
                status=event.get("status", "running"),
            )
        elif event_type == "meta":
            db.update_experiment(
                experiment_id,
                summary_json=json.dumps({"meta": event}),
            )
        elif event_type == "epoch":
            metrics = event.get("metrics", {})
            current = db.get_experiment(experiment_id)
            history = list(current["metrics"]) if current else []
            history.append(metrics)
            epoch = int(event.get("epoch", len(history)))
            total = int(event.get("total_epochs") or (current or {}).get("total_epochs") or 0)
            progress = float(event.get("progress") or (float(epoch) / total if total else 0.0))
            db.update_experiment(
                experiment_id,
                metrics_json=json.dumps(history),
                current_epoch=epoch,
                progress=min(progress, 0.99),
            )
        elif event_type == "checkpoint":
            self._register_checkpoint(experiment, event)
        elif event_type == "done":
            terminal["done"] = True
            self._complete(experiment, event)
        elif event_type == "error":
            terminal["done"] = True
            message = event.get("message", "Unknown Legacy worker error")
            trace = event.get("traceback")
            if trace:
                message = f"{message}\n\n{trace}"
            self._fail(experiment_id, message)
        elif event_type in {"metric", "progress", "log"}:
            # Events are already persisted; nothing else to update.
            pass

    def _register_checkpoint(self, experiment: dict, event: dict) -> None:
        experiment_id = experiment["id"]
        artifact_path = event.get("artifact_path")
        if not artifact_path or not Path(artifact_path).exists():
            return
        meta = _read_json(event.get("meta_path"))
        implementation = experiment["implementation"]
        model_id = db.new_id("mdl")
        epoch = event.get("epoch")
        model = db.create_model(
            model_id=model_id,
            name=f"{experiment['name']} · epoch {epoch}",
            implementation=implementation,
            architecture=experiment["config"]["architecture"],
            metadata={
                **meta,
                "checkpoint": True,
                "checkpoint_epoch": epoch,
                "metrics": event.get("metrics", {}),
                "source_experiment_id": experiment_id,
            },
            artifact_path=artifact_path,
            source_experiment_id=experiment_id,
            format_name=meta.get("format", "neuralab-json"),
            size_bytes=os.path.getsize(artifact_path),
        )
        db.append_event(
            experiment_id,
            "checkpoint_registered",
            {"model_id": model["id"], "epoch": epoch, "name": model["name"]},
        )

    def _complete(self, experiment: dict, event: dict) -> None:
        experiment_id = experiment["id"]
        artifact_path = event.get("artifact_path")
        meta = event.get("meta") or _read_json(event.get("meta_path"))
        model_id = None
        if artifact_path and Path(artifact_path).exists():
            model_id = db.new_id("mdl")
            model = db.create_model(
                model_id=model_id,
                name=experiment["name"],
                implementation=experiment["implementation"],
                architecture=experiment["config"]["architecture"],
                metadata={
                    **meta,
                    "source_experiment_id": experiment_id,
                    "final": True,
                },
                artifact_path=artifact_path,
                source_experiment_id=experiment_id,
                format_name=meta.get("format", "neuralab-json"),
                size_bytes=os.path.getsize(artifact_path),
            )
            db.append_event(
                experiment_id,
                "model_registered",
                {"model_id": model["id"], "name": model["name"]},
            )
        summary = event.get("summary") or meta.get("summary") or {}
        db.update_experiment(
            experiment_id,
            status="completed",
            summary_json=json.dumps(summary),
            model_id=model_id,
            progress=1.0,
            finished_at=db.utcnow(),
        )

    def _fail(self, experiment_id: str, message: str) -> None:
        db.update_experiment(
            experiment_id,
            status="failed",
            error=message,
            finished_at=db.utcnow(),
        )
        db.append_event(experiment_id, "failed", {"message": message})


_manager: JobManager | None = None


def get_manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager
