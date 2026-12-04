"""VLM/LLM video understanding: adapter, scene description, summarisation, and taxonomy tagging."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.vlm.adapter import (
        VLMClient,
        VLMError,
        VLMProviderError,
        VLMResponseError,
        VLMUsageStats,
    )
    from streamsense.vlm.prompts import sanitize_untrusted_text
    from streamsense.vlm.scene_describe import (
        describe_shots,
        heuristic_describe_shot,
        save_shot_descriptions,
    )
    from streamsense.vlm.summarize import (
        group_shots_into_scenes,
        summarize_video,
        verify_grounding,
    )
    from streamsense.vlm.tagging import (
        enforce_taxonomy,
        load_taxonomy,
        map_tag_to_vocabulary,
        tag_video,
    )

_EXPORTS: dict[str, str] = {
    "VLMClient": "streamsense.vlm.adapter",
    "VLMError": "streamsense.vlm.adapter",
    "VLMProviderError": "streamsense.vlm.adapter",
    "VLMResponseError": "streamsense.vlm.adapter",
    "VLMUsageStats": "streamsense.vlm.adapter",
    "sanitize_untrusted_text": "streamsense.vlm.prompts",
    "describe_shots": "streamsense.vlm.scene_describe",
    "heuristic_describe_shot": "streamsense.vlm.scene_describe",
    "save_shot_descriptions": "streamsense.vlm.scene_describe",
    "group_shots_into_scenes": "streamsense.vlm.summarize",
    "summarize_video": "streamsense.vlm.summarize",
    "verify_grounding": "streamsense.vlm.summarize",
    "enforce_taxonomy": "streamsense.vlm.tagging",
    "load_taxonomy": "streamsense.vlm.tagging",
    "map_tag_to_vocabulary": "streamsense.vlm.tagging",
    "tag_video": "streamsense.vlm.tagging",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "VLMClient",
    "VLMError",
    "VLMProviderError",
    "VLMResponseError",
    "VLMUsageStats",
    "describe_shots",
    "enforce_taxonomy",
    "group_shots_into_scenes",
    "heuristic_describe_shot",
    "load_taxonomy",
    "map_tag_to_vocabulary",
    "sanitize_untrusted_text",
    "save_shot_descriptions",
    "summarize_video",
    "tag_video",
    "verify_grounding",
]
