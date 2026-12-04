"""End-to-end StreamSense AI pipeline orchestration and caching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.pipeline.cache import StageCache, compute_media_signature
    from streamsense.pipeline.orchestrator import run_pipeline
    from streamsense.pipeline.stages import PipelineContext

_EXPORTS: dict[str, str] = {
    "StageCache": "streamsense.pipeline.cache",
    "compute_media_signature": "streamsense.pipeline.cache",
    "run_pipeline": "streamsense.pipeline.orchestrator",
    "PipelineContext": "streamsense.pipeline.stages",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "PipelineContext",
    "StageCache",
    "compute_media_signature",
    "run_pipeline",
]
