"""FastAPI application factory and ASGI entrypoint for StreamSense AI."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from streamsense.api.deps import AppState, limiter
from streamsense.api.jobs import JobStore
from streamsense.api.routes import router
from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.config import AppConfig, Secrets, load_config
from streamsense.logging_setup import setup_logging
from streamsense.pipeline.orchestrator import run_pipeline
from streamsense.schemas import PipelineManifest
from streamsense.search.index import VectorStore, create_vector_store

log = logging.getLogger(__name__)


def create_app(
    *,
    cfg: AppConfig | None = None,
    secrets: Secrets | None = None,
    db_path: str | Path | None = None,
    output_root: str | Path | None = None,
    vector_store: VectorStore | None = None,
    pipeline_runner: Callable[..., PipelineManifest] = run_pipeline,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    setup_logging("INFO")
    app_cfg = cfg or load_config()
    app_secrets = secrets or Secrets()
    out_root = Path(output_root) if output_root is not None else app_cfg.paths.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    resolved_db = Path(db_path) if db_path is not None else (out_root / "streamsense_jobs.db")
    job_store = JobStore(resolved_db)

    if vector_store is not None:
        v_store = vector_store
    else:
        qdrant_url = app_secrets.qdrant_url.strip() or None
        use_qdrant = app_cfg.search.backend == "qdrant"
        if use_qdrant and qdrant_url is not None:
            import httpx

            try:
                httpx.get(f"{qdrant_url.rstrip('/')}/healthz", timeout=0.5)
            except Exception:
                log.info("Qdrant server %s unreachable; using local FAISS vector store", qdrant_url)
                use_qdrant = False

        if use_qdrant:
            v_store = create_vector_store("qdrant", qdrant_url=qdrant_url)
        else:
            from streamsense.search.index import FaissStore

            idx_dir = out_root / "vector_index"
            if (idx_dir / "store.json").exists():
                try:
                    v_store = FaissStore.load(idx_dir)
                except Exception as exc:
                    log.warning("Failed to load persisted FAISS index: %s", exc)
                    v_store = create_vector_store("faiss")
            else:
                v_store = create_vector_store("faiss")

    fp_index = FingerprintIndex(db_path=out_root / "fingerprints.db")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        fp_index.close()
        job_store.close()

    app = FastAPI(
        title="StreamSense AI",
        description="Multilingual Audio-Video Intelligence Pipeline for OTT Content",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.state.streamsense = AppState(
        cfg=app_cfg,
        secrets=app_secrets,
        job_store=job_store,
        vector_store=v_store,
        fingerprint_index=fp_index,
        output_root=out_root,
        pipeline_runner=pipeline_runner,
    )
    app.include_router(router)
    return app


app = create_app()
