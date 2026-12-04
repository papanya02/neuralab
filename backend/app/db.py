"""SQLite persistence for experiments, events, models and saved architectures."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

from .config import DB_PATH, ensure_dirs

_LOCK = threading.RLock()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@contextmanager
def connection():
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    implementation TEXT NOT NULL,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '[]',
    summary_json TEXT,
    error TEXT,
    model_id TEXT,
    progress REAL NOT NULL DEFAULT 0,
    current_epoch INTEGER NOT NULL DEFAULT 0,
    total_epochs INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(experiment_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_exp_seq ON events(experiment_id, seq);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    implementation TEXT NOT NULL,
    architecture_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    source_experiment_id TEXT,
    format TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS architectures (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    implementation TEXT NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def init_db() -> None:
    with _LOCK, connection() as conn:
        conn.executescript(SCHEMA)


def _row_to_experiment(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["config"] = json.loads(data.pop("config_json"))
    data["metrics"] = json.loads(data.pop("metrics_json"))
    summary = data.pop("summary_json")
    data["summary"] = json.loads(summary) if summary else None
    return data


def create_experiment(
    *,
    name: str,
    implementation: str,
    config: dict,
    total_epochs: int,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    exp_id = experiment_id or new_id("exp")
    now = utcnow()
    with _LOCK, connection() as conn:
        conn.execute(
            """INSERT INTO experiments
               (id, name, implementation, status, config_json, metrics_json,
                total_epochs, created_at, updated_at)
               VALUES (?, ?, ?, 'queued', ?, '[]', ?, ?, ?)""",
            (exp_id, name, implementation, json.dumps(config), total_epochs, now, now),
        )
    return get_experiment(exp_id)  # type: ignore[return-value]


def get_experiment(experiment_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
    return _row_to_experiment(row) if row else None


def list_experiments(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    return [_row_to_experiment(r) for r in rows]


def update_experiment(experiment_id: str, **fields: Any) -> None:
    allowed = {
        "name", "status", "metrics_json", "summary_json", "error", "model_id",
        "progress", "current_epoch", "total_epochs", "started_at", "finished_at",
        "updated_at",
    }
    if not fields:
        return
    updates = []
    values = []
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported experiment field: {key}")
        updates.append(f"{key} = ?")
        values.append(value)
    updates.append("updated_at = ?")
    values.append(utcnow())
    values.append(experiment_id)
    with _LOCK, connection() as conn:
        conn.execute(
            f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?", values
        )


def set_experiment_metrics(experiment_id: str, metrics: list[dict]) -> None:
    update_experiment(experiment_id, metrics_json=json.dumps(metrics))


def append_event(experiment_id: str, event_type: str, payload: dict) -> int:
    with _LOCK, connection() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM events WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        seq = int(row["next"])
        conn.execute(
            """INSERT INTO events (experiment_id, seq, type, payload_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (experiment_id, seq, event_type, json.dumps(payload), utcnow()),
        )
    return seq


def list_events(experiment_id: str, after_seq: int = 0, limit: int = 500) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT seq, type, payload_json, created_at FROM events
               WHERE experiment_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?""",
            (experiment_id, after_seq, limit),
        ).fetchall()
    return [
        {
            "seq": row["seq"],
            "type": row["type"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def delete_experiment(experiment_id: str) -> bool:
    with _LOCK, connection() as conn:
        conn.execute("DELETE FROM events WHERE experiment_id = ?", (experiment_id,))
        cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
    return cur.rowcount > 0


def create_model(
    *,
    name: str,
    implementation: str,
    architecture: dict,
    metadata: dict,
    artifact_path: str,
    source_experiment_id: str | None,
    format_name: str,
    size_bytes: int,
    model_id: str | None = None,
) -> dict[str, Any]:
    model_id = model_id or new_id("mdl")
    with _LOCK, connection() as conn:
        conn.execute(
            """INSERT INTO models
               (id, name, implementation, architecture_json, metadata_json,
                artifact_path, source_experiment_id, format, size_bytes, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                model_id, name, implementation, json.dumps(architecture),
                json.dumps(metadata), artifact_path, source_experiment_id,
                format_name, size_bytes, utcnow(),
            ),
        )
    return get_model(model_id)  # type: ignore[return-value]


def _row_to_model(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["architecture"] = json.loads(data.pop("architecture_json"))
    data["metadata"] = json.loads(data.pop("metadata_json"))
    return data


def get_model(model_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return _row_to_model(row) if row else None


def list_models(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM models ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    return [_row_to_model(r) for r in rows]


def delete_model(model_id: str) -> dict[str, Any] | None:
    model = get_model(model_id)
    if model:
        with _LOCK, connection() as conn:
            conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
    return model


def create_architecture(
    *, name: str, implementation: str, config: dict, architecture_id: str | None = None
) -> dict[str, Any]:
    arch_id = architecture_id or new_id("arch")
    now = utcnow()
    with _LOCK, connection() as conn:
        conn.execute(
            """INSERT INTO architectures
               (id, name, implementation, config_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (arch_id, name, implementation, json.dumps(config), now, now),
        )
    return get_architecture(arch_id)  # type: ignore[return-value]


def get_architecture(architecture_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM architectures WHERE id = ?", (architecture_id,)
        ).fetchone()
    if not row:
        return None
    data = dict(row)
    data["config"] = json.loads(data.pop("config_json"))
    return data


def list_architectures() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM architectures ORDER BY updated_at DESC"
        ).fetchall()
    result = []
    for row in rows:
        data = dict(row)
        data["config"] = json.loads(data.pop("config_json"))
        result.append(data)
    return result


def delete_architecture(architecture_id: str) -> bool:
    with _LOCK, connection() as conn:
        cur = conn.execute(
            "DELETE FROM architectures WHERE id = ?", (architecture_id,)
        )
    return cur.rowcount > 0
