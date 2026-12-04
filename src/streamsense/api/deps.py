"""Shared API dependencies: application state, rate limiting, and API key auth."""

from __future__ import annotations

import secrets as py_secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address

from streamsense.api.jobs import JobStore
from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.config import AppConfig, Secrets
from streamsense.pipeline.orchestrator import run_pipeline
from streamsense.schemas import PipelineManifest
from streamsense.search.embeddings import TextEmbedder, VisualEmbedder
from streamsense.search.index import VectorStore

limiter = Limiter(key_func=get_remote_address)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass
class AppState:
    """In-process container for stores, embedders, config, and runner hook."""

    cfg: AppConfig
    secrets: Secrets
    job_store: JobStore
    vector_store: VectorStore
    fingerprint_index: FingerprintIndex
    output_root: Path
    pipeline_runner: Callable[..., PipelineManifest] = run_pipeline
    visual_embedder: VisualEmbedder | None = field(default=None)
    text_embedder: TextEmbedder | None = field(default=None)
    cancel_flags: dict[str, threading.Event] = field(default_factory=dict)

    def get_cancel_event(self, job_id: str) -> threading.Event:
        ev = self.cancel_flags.get(job_id)
        if ev is None:
            ev = threading.Event()
            self.cancel_flags[job_id] = ev
        return ev

    def request_cancel(self, job_id: str) -> None:
        self.get_cancel_event(job_id).set()

    def is_cancelled(self, job_id: str) -> bool:
        ev = self.cancel_flags.get(job_id)
        return ev.is_set() if ev is not None else False

    def get_visual_embedder(self) -> VisualEmbedder:
        if self.visual_embedder is None:
            self.visual_embedder = VisualEmbedder(model_name=self.cfg.search.frame_model)
        return self.visual_embedder

    def get_text_embedder(self) -> TextEmbedder:
        if self.text_embedder is None:
            self.text_embedder = TextEmbedder()
        return self.text_embedder


def get_app_state(request: Request) -> AppState:
    """FastAPI dependency returning the :class:`AppState` attached to ``app.state``."""
    state: Any = request.app.state.streamsense
    if not isinstance(state, AppState):
        raise RuntimeError("StreamSense AppState is not initialised")
    return state


StateDep = Annotated[AppState, Depends(get_app_state)]


def verify_api_key(
    state: StateDep,
    api_key: Annotated[str | None, Security(_api_key_header)] = None,
) -> None:
    """Enforce ``X-API-Key`` when ``STREAMSENSE_API_KEY`` is configured."""
    expected = state.secrets.streamsense_api_key.strip()
    if not expected:
        return
    if not api_key or not py_secrets.compare_digest(api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
