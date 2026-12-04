"""Subject-tracked 16:9-to-9:16 vertical video auto-reframing.

Why this design:
    * OTT platforms repurpose widescreen (16:9) highlights into vertical (9:16)
      Reels/Shorts. A static center crop cuts off off-center speakers or athletes.
    * We compute a per-frame target X center from ByteTrack ``TrackPoint`` boxes
      (preferring ``person`` tracks with hysteresis on the active track ID) and fall
      back to frame-difference motion saliency when tracks are absent.
    * Raw bounding-box centers jitter at frame rate; smoothing with a per-shot
      Exponential Moving Average (EMA) plus maximum panning-velocity clamping
      delivers broadcast-smooth camera motion while snapping cleanly at shot cuts.
"""

from __future__ import annotations

import logging
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import ReframeResult, Shot, TrackPoint

log = logging.getLogger(__name__)


def _make_even(val: int) -> int:
    rounded = max(2, int(round(val)))
    return rounded if rounded % 2 == 0 else rounded - 1


def _pick_primary_track_center(
    points: Sequence[TrackPoint],
    active_track_id: int | None,
) -> tuple[float, int | None]:
    """Select the dominant subject center X with track-ID hysteresis."""
    if not points:
        return 0.0, active_track_id

    best_score = -1.0
    best_cx = 0.0
    best_id: int | None = None

    for pt in points:
        x1, y1, x2, y2 = pt.xyxy
        area = max(1.0, (x2 - x1) * (y2 - y1))
        person_bonus = 2.0 if pt.cls.lower() == "person" else 1.0
        sticky_bonus = (
            1.35 if active_track_id is not None and pt.track_id == active_track_id else 1.0
        )
        score = area * (0.4 + pt.conf) * person_bonus * sticky_bonus
        if score > best_score:
            best_score = score
            best_cx = 0.5 * (x1 + x2)
            best_id = pt.track_id

    return best_cx, best_id


def _motion_saliency_center_x(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    fallback_x: float,
) -> float:
    """Estimate horizontal center of motion using frame differencing."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return fallback_x
    diff = cv2.absdiff(curr_gray, prev_gray)
    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    col_energy = thresh.sum(axis=0).astype(np.float64)
    total = float(col_energy.sum())
    if total < 255.0 * 12.0:
        return fallback_x
    xs = np.arange(curr_gray.shape[1], dtype=np.float64)
    return float(np.dot(xs, col_energy) / total)


def smooth_crop_trajectory(
    raw_centers: Sequence[float],
    *,
    fps: float = 25.0,
    cut_frames: set[int] | None = None,
    ema_alpha: float = 0.14,
    max_pan_speed_px_s: float = 240.0,
) -> tuple[np.ndarray, float]:
    """Smooth per-frame crop X centers via per-shot EMA and velocity clamping.

    Returns ``(smoothed_centers, jitter_reduction_ratio)``.
    """
    n = len(raw_centers)
    if n == 0:
        return np.zeros(0, dtype=np.float32), 0.0

    raw = np.asarray(raw_centers, dtype=np.float64)
    smoothed = np.empty_like(raw)
    cuts = cut_frames or set()
    max_step = max(1.0, max_pan_speed_px_s / max(fps, 1.0))

    smoothed[0] = raw[0]
    for i in range(1, n):
        if i in cuts:
            smoothed[i] = raw[i]
            continue
        target = ema_alpha * raw[i] + (1.0 - ema_alpha) * smoothed[i - 1]
        delta = float(np.clip(target - smoothed[i - 1], -max_step, max_step))
        smoothed[i] = smoothed[i - 1] + delta

    if n >= 3:
        raw_diffs = np.abs(np.diff(raw))
        smooth_diffs = np.abs(np.diff(smoothed))
        # Exclude explicit shot-cut jumps from smoothness comparison.
        keep_mask = np.array([(idx + 1) not in cuts for idx in range(n - 1)], dtype=bool)
        raw_j = float(np.mean(raw_diffs[keep_mask])) if np.any(keep_mask) else 0.0
        smooth_j = float(np.mean(smooth_diffs[keep_mask])) if np.any(keep_mask) else 0.0
        jitter_reduction = max(0.0, (raw_j - smooth_j) / raw_j) if raw_j > 1e-6 else 0.0
    else:
        jitter_reduction = 0.0

    return smoothed.astype(np.float32), round(float(jitter_reduction), 4)


def reframe_video(
    video_path: str | Path,
    out_path: str | Path,
    *,
    tracks: Sequence[TrackPoint] | None = None,
    shots: Sequence[Shot] | None = None,
    target_aspect: tuple[int, int] = (9, 16),
    out_height: int | None = None,
    ema_alpha: float = 0.14,
    max_pan_speed_px_s: float = 240.0,
    crf: int = 22,
) -> ReframeResult:
    """Reframe a landscape video into 9:16 vertical format following the active subject."""
    src = Path(video_path)
    dst = Path(out_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for reframing: {src}")

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0

        crop_h = _make_even(src_h)
        desired_crop_w = int(round(crop_h * target_aspect[0] / target_aspect[1]))
        crop_w = min(_make_even(src_w), _make_even(desired_crop_w))
        if out_height is not None:
            final_h = _make_even(out_height)
            final_w = _make_even(int(round(final_h * target_aspect[0] / target_aspect[1])))
        else:
            final_h = crop_h
            final_w = crop_w

        by_frame: dict[int, list[TrackPoint]] = defaultdict(list)
        if tracks:
            for pt in tracks:
                by_frame[pt.frame].append(pt)

        cut_frames = {s.start_frame for s in (shots or []) if s.start_frame > 0}

        # Pass 1: read frames & gather raw horizontal saliency centers.
        raw_centers: list[float] = []
        frames_rgb_or_bgr: list[np.ndarray] = []
        prev_gray: np.ndarray | None = None
        last_center = src_w * 0.5
        active_id: int | None = None
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            pts = by_frame.get(frame_idx)
            if pts:
                cx, active_id = _pick_primary_track_center(pts, active_id)
                last_center = cx
            else:
                cx = _motion_saliency_center_x(prev_gray, gray, last_center)
                last_center = cx
            raw_centers.append(cx)
            frames_rgb_or_bgr.append(frame)
            prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()

    if not frames_rgb_or_bgr:
        raise RuntimeError(f"No frames read from {src}")

    smoothed_x, jitter_reduction = smooth_crop_trajectory(
        raw_centers,
        fps=fps,
        cut_frames=cut_frames,
        ema_alpha=ema_alpha,
        max_pan_speed_px_s=max_pan_speed_px_s,
    )

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_f:
        tmp_vid = Path(tmp_f.name)

    try:
        writer = cv2.VideoWriter(
            str(tmp_vid),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
            fps,
            (final_w, final_h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter for {tmp_vid}")
        try:
            for i, frame in enumerate(frames_rgb_or_bgr):
                cx = float(smoothed_x[i])
                x0 = int(round(cx - crop_w * 0.5))
                x0 = max(0, min(src_w - crop_w, x0))
                y0 = max(0, (src_h - crop_h) // 2)
                cropped = frame[y0 : y0 + crop_h, x0 : x0 + crop_w]
                if cropped.shape[1] != final_w or cropped.shape[0] != final_h:
                    cropped = cv2.resize(cropped, (final_w, final_h), interpolation=cv2.INTER_AREA)
                writer.write(cropped)
        finally:
            writer.release()

        info = probe_media(src)
        if info.audio_codec is not None:
            run_ffmpeg(
                [
                    "-i",
                    str(tmp_vid),
                    "-i",
                    str(src),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ]
            )
        else:
            run_ffmpeg(
                [
                    "-i",
                    str(tmp_vid),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ]
            )
    finally:
        tmp_vid.unlink(missing_ok=True)

    mean_cx = round(float(np.mean(smoothed_x)), 2)
    log.info(
        "Reframed %s (%dx%d -> %dx%d, %d frames, jitter reduction=%.1f%%) -> %s",
        src,
        src_w,
        src_h,
        final_w,
        final_h,
        len(frames_rgb_or_bgr),
        jitter_reduction * 100.0,
        dst,
    )
    return ReframeResult(
        output_path=str(dst),
        source_width=src_w,
        source_height=src_h,
        target_width=final_w,
        target_height=final_h,
        num_frames=len(frames_rgb_or_bgr),
        mean_crop_center_x=mean_cx,
        jitter_reduction_ratio=jitter_reduction,
    )
