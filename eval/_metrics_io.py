"""Shared JSON persistence helper for eval/ scripts writing into reports/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_METRICS_PATH = Path("reports/metrics.json")


def update_metrics_json(
    section: str, payload: dict[str, Any], path: Path = DEFAULT_METRICS_PATH
) -> Path:
    """Merge ``{section: payload}`` into ``reports/metrics.json`` cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[section] = payload
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return path
