"""Neural Lab FastAPI application."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, ensure_dirs
from .db import init_db
from .legacy_service import LegacyRuntimeError, LegacyServiceError, get_service
from .routers import architectures, cnn, datasets, experiments, health, models


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    init_db()
    yield
    get_service().stop()


app = FastAPI(
    title="Neural Lab API",
    version="1.0.0",
    description=(
        "Adapter API around Michael Nielsen's original neural network implementations. "
        "All neural-network computation runs in an isolated Python 2.7 process using the "
        "unmodified source in src/."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)

for router in (
    health.router,
    datasets.router,
    architectures.router,
    experiments.router,
    models.router,
    cnn.router,
):
    app.include_router(router)


@app.exception_handler(LegacyRuntimeError)
async def legacy_runtime_error_handler(request: Request, exc: LegacyRuntimeError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc), "kind": "legacy_runtime_unavailable"},
    )


@app.exception_handler(LegacyServiceError)
async def legacy_service_error_handler(request: Request, exc: LegacyServiceError) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "detail": str(exc),
            "kind": "legacy_service_error",
            "traceback": exc.traceback_text,
        },
    )


@app.get("/api")
def api_root() -> dict:
    return {
        "name": "Neural Lab API",
        "docs": "/docs",
        "legacy_source": str(ROOT / "src"),
        "principle": "The original Legacy implementations are the computational source of truth.",
    }


FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        try:
            if candidate.is_relative_to(FRONTEND_DIST.resolve()) and candidate.is_file():
                return FileResponse(candidate)
        except Exception:
            pass
        return FileResponse(FRONTEND_DIST / "index.html")

else:

    @app.get("/", include_in_schema=False)
    def dev_root() -> dict:
        return {
            "message": "Neural Lab API is running. The frontend has not been built yet.",
            "frontend": "cd frontend && npm run dev",
            "docs": "/docs",
        }
