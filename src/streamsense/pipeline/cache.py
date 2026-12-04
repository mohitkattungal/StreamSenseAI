"""Content-addressed per-stage cache for deterministic resumable pipeline runs.

Why this design:
    * Video intelligence pipelines are multi-minute workflows: if dubbing or VLM
      fails partway through, re-running shot detection, Whisper ASR, and YOLOv8
      tracking from scratch wastes CPU/GPU time and API quota.
    * Hashing the input file (header + size + tail) alongside stage parameters lets
      each stage record its serialised JSON outputs and skip redundant compute on
      re-runs unless ``use_cache=False``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


def compute_media_signature(path: str | Path) -> str:
    """Compute a fast deterministic SHA-256 signature from file size + head/tail bytes."""
    p = Path(path)
    stat = p.stat()
    h = hashlib.sha256()
    h.update(str(stat.st_size).encode("utf-8"))
    chunk = 65536
    with p.open("rb") as fh:
        h.update(fh.read(chunk))
        if stat.st_size > chunk:
            fh.seek(max(0, stat.st_size - chunk))
            h.update(fh.read(chunk))
    return h.hexdigest()[:16]


class StageCache:
    """File-backed JSON cache scoped by media signature and stage name."""

    def __init__(self, cache_root: str | Path, media_signature: str) -> None:
        self.root = Path(cache_root) / "pipeline" / media_signature
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, stage: str, config_key: str = "default") -> Path:
        digest = hashlib.sha256(config_key.encode("utf-8")).hexdigest()[:10]
        return self.root / f"{stage}_{digest}.json"

    def load_json(self, stage: str, config_key: str = "default") -> dict[str, Any] | None:
        path = self._entry_path(stage, config_key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            log.warning("Ignoring corrupt cache file %s: %s", path, exc)
            return None

    def save_json(self, stage: str, payload: dict[str, Any], config_key: str = "default") -> Path:
        path = self._entry_path(stage, config_key)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path
