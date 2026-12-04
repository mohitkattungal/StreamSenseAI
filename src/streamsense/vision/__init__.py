"""Computer vision modules: YOLOv8 detection, ByteTrack tracking, YOLOv8-seg, fine-tuning."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.vision.detect import (
        benchmark_onnx_vs_pytorch,
        detect_video,
        detections_to_dataframe,
        load_detections_parquet,
        resolve_device,
        save_detections_parquet,
    )
    from streamsense.vision.segment import (
        blur_video_masks,
        extract_mask_areas,
        save_segmentation_parquet,
    )
    from streamsense.vision.track import (
        draw_tracks_video,
        load_tracks_parquet,
        save_tracks_parquet,
        summarize_tracks,
        track_video,
    )
    from streamsense.vision.train_yolo import load_finetune_config, train_yolo_domain

_EXPORTS: dict[str, str] = {
    "benchmark_onnx_vs_pytorch": "streamsense.vision.detect",
    "detect_video": "streamsense.vision.detect",
    "detections_to_dataframe": "streamsense.vision.detect",
    "load_detections_parquet": "streamsense.vision.detect",
    "resolve_device": "streamsense.vision.detect",
    "save_detections_parquet": "streamsense.vision.detect",
    "blur_video_masks": "streamsense.vision.segment",
    "extract_mask_areas": "streamsense.vision.segment",
    "save_segmentation_parquet": "streamsense.vision.segment",
    "draw_tracks_video": "streamsense.vision.track",
    "load_tracks_parquet": "streamsense.vision.track",
    "save_tracks_parquet": "streamsense.vision.track",
    "summarize_tracks": "streamsense.vision.track",
    "track_video": "streamsense.vision.track",
    "load_finetune_config": "streamsense.vision.train_yolo",
    "train_yolo_domain": "streamsense.vision.train_yolo",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "benchmark_onnx_vs_pytorch",
    "blur_video_masks",
    "detect_video",
    "detections_to_dataframe",
    "draw_tracks_video",
    "extract_mask_areas",
    "load_detections_parquet",
    "load_finetune_config",
    "load_tracks_parquet",
    "resolve_device",
    "save_detections_parquet",
    "save_segmentation_parquet",
    "save_tracks_parquet",
    "summarize_tracks",
    "track_video",
    "train_yolo_domain",
]
