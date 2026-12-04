"""FastAPI service, SQLite job queue, and dependencies for StreamSense AI."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.api.deps import AppState
    from streamsense.api.jobs import JobStore
    from streamsense.api.main import app, create_app

_EXPORTS: dict[str, str] = {
    "AppState": "streamsense.api.deps",
    "JobStore": "streamsense.api.jobs",
    "app": "streamsense.api.main",
    "create_app": "streamsense.api.main",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = ["AppState", "JobStore", "app", "create_app"]
