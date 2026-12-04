"""Instance segmentation with YOLOv8-seg for privacy/background blur and subject-area features.

Why this design:
    * Pixel-accurate foreground masks enable two practical OTT workflows:
      (1) **privacy/background blur** (blurs detected people for compliance or
      creates portrait bokeh by blurring everything outside the subject mask), and
      (2) **mask-based subject area** ratio per frame, which quantifies visual
      prominence for highlight scoring without needing a separate saliency model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd

from streamsense.schemas import SegmentationFrame
from streamsense.vision.detect import ensure_vision_cache_env, resolve_device

log = logging.getLogger(__name__)

BlurMode = Literal["privacy", "background"]


def _combine_instance_masks(
    res: object,
    frame_h: int,
    frame_w: int,
    *,
    target_classes: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build combined boolean foreground and person masks from a YOLOv8-seg result."""
    fg_mask = np.zeros((frame_h, frame_w), dtype=bool)
    person_mask = np.zeros((frame_h, frame_w), dtype=bool)

    masks = getattr(res, "masks", None)
    boxes = getattr(res, "boxes", None)
    names: dict[int, str] = getattr(res, "names", {}) or {}
    if masks is None or masks.data is None or boxes is None or len(boxes) == 0:
        return fg_mask, person_mask, 0

    mask_tensors = masks.data.cpu().numpy()
    cls_arr = boxes.cls.cpu().numpy().astype(int)
    count = 0

    for raw_mask, cid in zip(mask_tensors, cls_arr, strict=True):
        cls_name = str(names.get(int(cid), str(cid)))
        if target_classes is not None and cls_name not in target_classes:
            continue
        resized = cv2.resize(raw_mask.astype(np.float32), (frame_w, frame_h)) > 0.5
        fg_mask |= resized
        if cls_name == "person":
            person_mask |= resized
        count += 1
    return fg_mask, person_mask, count


def extract_mask_areas(
    video_path: str | Path,
    *,
    weights: str | Path = "yolov8n-seg.pt",
    conf: float = 0.35,
    iou: float = 0.5,
    frame_stride: int = 3,
    imgsz: int = 640,
    device: str = "auto",
) -> list[SegmentationFrame]:
    """Compute per-frame foreground and person mask area fractions across ``video_path``."""
    ensure_vision_cache_env()
    from ultralytics import YOLO

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

    resolved_device = resolve_device(device)
    model = YOLO(str(weights), task="segment")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    outputs: list[SegmentationFrame] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                h, w = frame.shape[:2]
                res = model.predict(
                    frame,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    device=resolved_device,
                    verbose=False,
                )[0]
                fg_mask, person_mask, n_inst = _combine_instance_masks(res, h, w)
                total_px = float(max(1, h * w))
                outputs.append(
                    SegmentationFrame(
                        frame=frame_idx,
                        t=round(frame_idx / fps, 4),
                        subject_area_ratio=round(float(fg_mask.sum()) / total_px, 5),
                        person_area_ratio=round(float(person_mask.sum()) / total_px, 5),
                        num_instances=n_inst,
                    )
                )
            frame_idx += 1
    finally:
        cap.release()

    log.info(
        "Extracted segmentation mask areas for %d sampled frames in %s", len(outputs), src.name
    )
    return outputs


def blur_video_masks(
    video_path: str | Path,
    out_path: str | Path,
    *,
    mode: BlurMode = "privacy",
    weights: str | Path = "yolov8n-seg.pt",
    conf: float = 0.35,
    iou: float = 0.5,
    imgsz: int = 640,
    blur_ksize: int = 45,
    target_classes: set[str] | None = None,
    device: str = "auto",
) -> Path:
    """Export a video with either masked instances blurred (``privacy``) or background blurred."""
    ensure_vision_cache_env()
    from ultralytics import YOLO

    src = Path(video_path)
    dst = Path(out_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    resolved_device = resolve_device(device)
    model = YOLO(str(weights), task="segment")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for {dst}")

    effective_targets = (
        target_classes
        if target_classes is not None
        else ({"person"} if mode == "privacy" else None)
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(
                frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=resolved_device,
                verbose=False,
            )[0]
            fg_mask, _, _ = _combine_instance_masks(
                res, height, width, target_classes=effective_targets
            )
            blurred = cv2.GaussianBlur(frame, (k, k), 0)
            out_frame = frame.copy()
            if mode == "privacy":
                out_frame[fg_mask] = blurred[fg_mask]
            else:
                out_frame[~fg_mask] = blurred[~fg_mask]
            writer.write(out_frame)
    finally:
        cap.release()
        writer.release()

    log.info("Wrote %s-blurred video -> %s", mode, dst)
    return dst


def save_segmentation_parquet(frames: list[SegmentationFrame], out_path: str | Path) -> Path:
    """Save segmentation frame metrics to Parquet."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([f.model_dump() for f in frames])
    if df.empty:
        df = pd.DataFrame(
            columns=["frame", "t", "subject_area_ratio", "person_area_ratio", "num_instances"]
        )
    df.to_parquet(dst, index=False)
    return dst
