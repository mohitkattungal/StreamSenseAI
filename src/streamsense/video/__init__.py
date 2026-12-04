"""Video processing utilities: shot detection, clipping, and ABR/HLS transcoding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.video.clipping import (
        cut_accurate,
        cut_fast,
        extract_clip,
        extract_shot_clips,
    )
    from streamsense.video.highlights import (
        assemble_highlight_reel,
        render_debug_overlay,
        score_shots,
    )
    from streamsense.video.reframe import reframe_video, smooth_crop_trajectory
    from streamsense.video.shots import detect_shots, load_shots_json, save_shots_json
    from streamsense.video.transcode import (
        DEFAULT_ABR_LADDER,
        RenditionSpec,
        package_hls,
        transcode_abr_ladder,
        transcode_rendition,
    )

_EXPORTS: dict[str, str] = {
    "cut_accurate": "streamsense.video.clipping",
    "cut_fast": "streamsense.video.clipping",
    "extract_clip": "streamsense.video.clipping",
    "extract_shot_clips": "streamsense.video.clipping",
    "assemble_highlight_reel": "streamsense.video.highlights",
    "render_debug_overlay": "streamsense.video.highlights",
    "score_shots": "streamsense.video.highlights",
    "reframe_video": "streamsense.video.reframe",
    "smooth_crop_trajectory": "streamsense.video.reframe",
    "detect_shots": "streamsense.video.shots",
    "load_shots_json": "streamsense.video.shots",
    "save_shots_json": "streamsense.video.shots",
    "DEFAULT_ABR_LADDER": "streamsense.video.transcode",
    "RenditionSpec": "streamsense.video.transcode",
    "package_hls": "streamsense.video.transcode",
    "transcode_abr_ladder": "streamsense.video.transcode",
    "transcode_rendition": "streamsense.video.transcode",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "DEFAULT_ABR_LADDER",
    "RenditionSpec",
    "assemble_highlight_reel",
    "cut_accurate",
    "cut_fast",
    "detect_shots",
    "extract_clip",
    "extract_shot_clips",
    "load_shots_json",
    "package_hls",
    "reframe_video",
    "render_debug_overlay",
    "save_shots_json",
    "score_shots",
    "smooth_crop_trajectory",
    "transcode_abr_ladder",
    "transcode_rendition",
]
