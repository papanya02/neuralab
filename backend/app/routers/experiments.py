"""Experiment lifecycle, SSE progress streaming, comparison and export."""
from __future__ import annotations

import asyncio
import csv
import io
import json
from typing import AsyncIterator

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse

from .. import db
from ..jobs import get_manager
from ..schemas import ExperimentCreate
from ..validation import validate_experiment

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.post("")
def create_experiment(payload: ExperimentCreate) -> dict:
    validation = validate_experiment(payload)
    if not validation["valid"]:
        raise HTTPException(status_code=422, detail=validation)

    config = payload.model_dump()
    config["resolved"] = validation["resolved"]
    experiment = db.create_experiment(
        name=payload.name,
        implementation=payload.architecture.implementation,
        config=config,
        total_epochs=payload.training.epochs,
    )
    get_manager().start(experiment, validation)
    return {"experiment": db.get_experiment(experiment["id"]), "validation": validation}


@router.get("")
def list_experiments(
    limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)
) -> dict:
    return {"experiments": db.list_experiments(limit=limit, offset=offset)}


@router.get("/compare")
def compare_experiments(ids: str = Query(..., description="Comma-separated experiment ids")) -> dict:
    result = []
    for experiment_id in [part.strip() for part in ids.split(",") if part.strip()]:
        experiment = db.get_experiment(experiment_id)
        if not experiment:
            raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_id}")
        result.append(experiment)
    return {"experiments": result}


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> dict:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return {"experiment": experiment}


@router.post("/{experiment_id}/cancel")
def cancel_experiment(experiment_id: str) -> dict:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment["status"] in {"completed", "failed", "cancelled"}:
        return {"experiment": experiment, "cancelled": False}
    cancelled = get_manager().cancel(experiment_id)
    if not cancelled:
        db.update_experiment(
            experiment_id,
            status="cancelled",
            finished_at=db.utcnow(),
            error="Cancelled before the Legacy worker started.",
        )
        db.append_event(experiment_id, "cancelled", {"message": "Cancelled before worker start."})
    return {"experiment": db.get_experiment(experiment_id), "cancelled": True}


@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: str) -> dict:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if experiment["status"] not in {"completed", "failed", "cancelled"}:
        get_manager().cancel(experiment_id)
    db.delete_experiment(experiment_id)
    return {"deleted": experiment_id}


@router.get("/{experiment_id}/events")
async def experiment_events(
    experiment_id: str,
    request: Request,
    after: int = Query(0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    start = after
    if last_event_id:
        try:
            start = max(start, int(last_event_id))
        except ValueError:
            pass

    async def stream() -> AsyncIterator[str]:
        last_seq = start
        idle_ticks = 0
        while True:
            if await request.is_disconnected():
                break
            events = db.list_events(experiment_id, after_seq=last_seq, limit=500)
            for event in events:
                last_seq = event["seq"]
                idle_ticks = 0
                yield (
                    f"id: {event['seq']}\n"
                    f"event: {event['type']}\n"
                    f"data: {json.dumps(event)}\n\n"
                )
            current = db.get_experiment(experiment_id)
            if current is None:
                yield "event: error\ndata: {\"message\":\"Experiment removed\"}\n\n"
                break
            if not events:
                idle_ticks += 1
                if current["status"] in {"completed", "failed", "cancelled"}:
                    yield f"event: snapshot\ndata: {json.dumps({'experiment': current})}\n\n"
                    break
                if idle_ticks % 20 == 0:
                    yield ": keep-alive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{experiment_id}/history")
def experiment_history(
    experiment_id: str,
    after: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=2000),
) -> dict:
    if not db.get_experiment(experiment_id):
        raise HTTPException(status_code=404, detail="Experiment not found")
    return {"events": db.list_events(experiment_id, after_seq=after, limit=limit)}


@router.get("/{experiment_id}/export")
def export_experiment(
    experiment_id: str, format: str = Query("json", pattern="^(json|csv)$")
) -> Response:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")

    if format == "json":
        payload = json.dumps(experiment, indent=2)
        return Response(
            content=payload,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{experiment_id}.json"'
            },
        )

    rows = experiment.get("metrics") or []
    fieldnames = ["epoch", "duration", "training_cost", "training_accuracy",
                  "evaluation_cost", "evaluation_accuracy", "test_accuracy"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{experiment_id}.csv"'
        },
    )
