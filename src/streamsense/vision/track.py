"""Multi-object tracking via ByteTrack + trajectory statistics and trail debug rendering.

Why this design:
    * ByteTrack associates *both* high-confidence and low-confidence detections via
      two-stage IoU + Kalman motion prediction, preserving track IDs through brief
      partial occlusions or motion blur without an expensive Re-ID CNN.
    * Exporting track tables to Parquet alongside per-track summaries (dwell time,
      speed in px/s, mean area ratio) feeds both downstream auto-reframing (P7)
      and highlight object-activity scoring.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from pathlib import Path

import cv2
import pandas as pd

from streamsense.schemas import TrackPoint, TrackSummary
from streamsense.vision.detect import ensure_vision_cache_env, resolve_device

log = logging.getLogger(__name__)


def track_video(
    video_path: str | Path,
    *,
    weights: str | Path = "yolov8n.pt",
    tracker: str = "bytetrack.yaml",
    conf: float = 0.35,
    iou: float = 0.5,
    imgsz: int = 640,
    frame_stride: int = 1,
    device: str = "auto",
) -> list[TrackPoint]:
    """Run Ultralytics ByteTrack sequentially across ``video_path`` frames."""
    ensure_vision_cache_env()
    from ultralytics import YOLO

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")

    resolved_device = resolve_device(device)
    model = YOLO(str(weights), task="detect")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    points: list[TrackPoint] = []
    stride = max(1, int(frame_stride))
    last_center: dict[int, tuple[float, float, float]] = {}  # track_id -> (t, cx, cy)
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue
            t_sec = round(frame_idx / fps, 4)
            results = model.track(
                frame,
                persist=True,
                tracker=tracker,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=resolved_device,
                verbose=False,
            )
            res = results[0]
            names: dict[int, str] = res.names or {}
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                id_arr = boxes.id.cpu().numpy().astype(int)

                for box, score, cid, tid in zip(xyxy_arr, conf_arr, cls_arr, id_arr, strict=True):
                    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    speed = 0.0
                    if tid in last_center:
                        prev_t, prev_cx, prev_cy = last_center[tid]
                        dt = t_sec - prev_t
                        if dt > 1e-6:
                            speed = math.hypot(cx - prev_cx, cy - prev_cy) / dt
                    last_center[tid] = (t_sec, cx, cy)

                    points.append(
                        TrackPoint(
                            frame=frame_idx,
                            t=t_sec,
                            track_id=int(tid),
                            cls_id=int(cid),
                            cls=str(names.get(int(cid), str(cid))),
                            conf=round(float(score), 4),
                            xyxy=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
                            speed_px_s=round(float(speed), 2),
                        )
                    )
            frame_idx += 1
    finally:
        cap.release()

    unique_ids = len({p.track_id for p in points})
    log.info(
        "Tracked %d point(s) across %d unique track IDs in %s (frames=%d)",
        len(points),
        unique_ids,
        src.name,
        frame_idx,
    )
    return points


def summarize_tracks(
    points: list[TrackPoint],
    *,
    frame_width: int,
    frame_height: int,
) -> list[TrackSummary]:
    """Aggregate per-track dwell time, mean speed, and mean normalized area."""
    if not points:
        return []
    frame_area = max(1.0, float(frame_width * frame_height))
    grouped: dict[int, list[TrackPoint]] = defaultdict(list)
    for pt in points:
        grouped[pt.track_id].append(pt)

    summaries: list[TrackSummary] = []
    for tid, pts in sorted(grouped.items()):
        pts_sorted = sorted(pts, key=lambda p: p.frame)
        first_t = pts_sorted[0].t
        last_t = pts_sorted[-1].t
        mean_speed = sum(p.speed_px_s for p in pts_sorted) / len(pts_sorted)
        mean_area = sum(
            max(0.0, (p.xyxy[2] - p.xyxy[0]) * (p.xyxy[3] - p.xyxy[1])) / frame_area
            for p in pts_sorted
        ) / len(pts_sorted)
        summaries.append(
            TrackSummary(
                track_id=tid,
                cls=pts_sorted[0].cls,
                first_t=first_t,
                last_t=last_t,
                dwell_s=round(max(0.0, last_t - first_t), 4),
                num_points=len(pts_sorted),
                mean_speed_px_s=round(mean_speed, 2),
                mean_area_ratio=round(mean_area, 5),
            )
        )
    return summaries


def save_tracks_parquet(points: list[TrackPoint], out_path: str | Path) -> Path:
    """Persist track points to Apache Parquet."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not points:
        df = pd.DataFrame(
            columns=[
                "frame",
                "t",
                "track_id",
                "cls_id",
                "cls",
                "conf",
                "x1",
                "y1",
                "x2",
                "y2",
                "speed_px_s",
            ]
        )
    else:
        df = pd.DataFrame(
            [
                {
                    "frame": p.frame,
                    "t": p.t,
                    "track_id": p.track_id,
                    "cls_id": p.cls_id,
                    "cls": p.cls,
                    "conf": p.conf,
                    "x1": p.xyxy[0],
                    "y1": p.xyxy[1],
                    "x2": p.xyxy[2],
                    "y2": p.xyxy[3],
                    "speed_px_s": p.speed_px_s,
                }
                for p in points
            ]
        )
    df.to_parquet(dst, index=False)
    return dst


def load_tracks_parquet(path: str | Path) -> list[TrackPoint]:
    """Load track points from Parquet into validated :class:`TrackPoint` objects."""
    df = pd.read_parquet(Path(path))
    return [
        TrackPoint(
            frame=int(r["frame"]),
            t=float(r["t"]),
            track_id=int(r["track_id"]),
            cls_id=int(r["cls_id"]),
            cls=str(r["cls"]),
            conf=float(r["conf"]),
            xyxy=(float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
            speed_px_s=float(r["speed_px_s"]),
        )
        for r in df.to_dict(orient="records")
    ]


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic vivid BGR colour per track ID."""
    return (
        int((track_id * 67 + 90) % 210 + 45),
        int((track_id * 131 + 50) % 210 + 45),
        int((track_id * 199 + 110) % 210 + 45),
    )


def draw_tracks_video(
    video_path: str | Path,
    points: list[TrackPoint],
    out_path: str | Path,
    *,
    trail_len: int = 25,
) -> Path:
    """Render bounding boxes, track IDs, and motion trails onto a debug MP4."""
    src = Path(video_path)
    dst = Path(out_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    by_frame: dict[int, list[TrackPoint]] = defaultdict(list)
    for pt in points:
        by_frame[pt.frame].append(pt)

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

    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=trail_len))
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for pt in by_frame.get(frame_idx, []):
                col = _color_for_id(pt.track_id)
                x1, y1, x2, y2 = (
                    int(pt.xyxy[0]),
                    int(pt.xyxy[1]),
                    int(pt.xyxy[2]),
                    int(pt.xyxy[3]),
                )
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                trails[pt.track_id].append((cx, cy))

                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                label = f"#{pt.track_id} {pt.cls} {pt.conf:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    col,
                    2,
                    cv2.LINE_AA,
                )
                pts_list = list(trails[pt.track_id])
                for p0, p1 in zip(pts_list[:-1], pts_list[1:], strict=True):
                    cv2.line(frame, p0, p1, col, 2)

            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    log.info("Rendered tracking debug video -> %s", dst)
    return dst
