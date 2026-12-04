"""Shot boundary detection and keyframe extraction.

Why this design:
    * We expose both **PySceneDetect** (``content`` HSV pixel-delta and ``adaptive``
      rolling-average detectors) and a self-contained **OpenCV HSV histogram
      detector** (``histogram``) implemented from scratch using 2D Hue-Saturation
      histograms and Bhattacharyya distance.
    * Implementing the histogram detector directly makes the underlying signal
      processing easy to inspect, tune, and explain in interviews (why HSV resists
      minor brightness shifts better than raw RGB; why Bhattacharyya distance in
      ``[0, 1]`` gives a scale-free cut score).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video

from streamsense.schemas import Shot

log = logging.getLogger(__name__)

DetectorKind = Literal["content", "adaptive", "histogram"]
KeyframeMode = Literal["middle", "sharpest"]


def _resolve_histogram_threshold(threshold: float) -> float:
    """Map PySceneDetect-scale thresholds (e.g. 27.0) into Bhattacharyya ``[0, 1]`` if > 1.0."""
    if threshold <= 1.0:
        return threshold
    return min(0.95, max(0.05, threshold / 100.0))


def _detect_with_scenedetect(
    video_path: Path,
    *,
    detector: Literal["content", "adaptive"],
    threshold: float,
    min_shot_len_s: float,
) -> tuple[list[tuple[int, int, float, float]], float, int]:
    """Detect shots using PySceneDetect and return ``(ranges, fps, total_frames)``."""
    video = open_video(str(video_path))
    fps = float(video.frame_rate) or 25.0
    total_frames = int(video.duration.get_frames())
    min_scene_len = max(1, round(min_shot_len_s * fps))

    manager = SceneManager()
    if detector == "content":
        manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_scene_len))
    else:
        adaptive_thresh = threshold if threshold < 10.0 else 3.0
        manager.add_detector(
            AdaptiveDetector(adaptive_threshold=adaptive_thresh, min_scene_len=min_scene_len)
        )

    manager.detect_scenes(video, show_progress=False)
    scene_list = manager.get_scene_list()

    if not scene_list:
        duration_s = total_frames / fps if total_frames > 0 else 0.0
        return [(0, max(0, total_frames - 1), 0.0, duration_s)], fps, total_frames

    ranges: list[tuple[int, int, float, float]] = []
    for start_tc, end_tc in scene_list:
        s_frame = int(start_tc.get_frames())
        e_frame = max(s_frame, int(end_tc.get_frames()) - 1)
        ranges.append(
            (s_frame, e_frame, float(start_tc.get_seconds()), float(end_tc.get_seconds()))
        )
    return ranges, fps, total_frames


def _hsv_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute an L1-normalised 32x32 2D Hue-Saturation histogram for a BGR frame."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _detect_with_histogram(
    video_path: Path,
    *,
    threshold: float,
    min_shot_len_s: float,
) -> tuple[list[tuple[int, int, float, float]], float, int]:
    """Detect hard cuts via frame-to-frame HSV histogram Bhattacharyya distance."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    min_frames = max(1, round(min_shot_len_s * fps))
    bhatt_thresh = _resolve_histogram_threshold(threshold)

    cut_frames: list[int] = [0]
    prev_hist: np.ndarray | None = None
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            curr_hist = _hsv_histogram(frame)
            if prev_hist is not None:
                dist = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
                if dist >= bhatt_thresh and (frame_idx - cut_frames[-1]) >= min_frames:
                    cut_frames.append(frame_idx)
            prev_hist = curr_hist
            frame_idx += 1
    finally:
        cap.release()

    total_frames = frame_idx
    if total_frames == 0:
        return [], fps, 0

    ranges: list[tuple[int, int, float, float]] = []
    boundaries = [*cut_frames, total_frames]
    for s_f, next_f in zip(boundaries[:-1], boundaries[1:], strict=True):
        e_f = max(s_f, next_f - 1)
        ranges.append((s_f, e_f, round(s_f / fps, 4), round(next_f / fps, 4)))
    return ranges, fps, total_frames


def _extract_keyframes(
    video_path: Path,
    ranges: list[tuple[int, int, float, float]],
    keyframes_dir: Path,
    *,
    mode: KeyframeMode = "middle",
) -> list[str | None]:
    """Extract one JPEG keyframe per shot (middle frame or Laplacian-sharpest sample)."""
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video for keyframes: {video_path}")

    paths: list[str | None] = []
    try:
        for shot_id, (s_f, e_f, _, _) in enumerate(ranges):
            if mode == "middle" or e_f <= s_f:
                candidates = [(s_f + e_f) // 2]
            else:
                step = max(1, (e_f - s_f) // 8)
                candidates = list(range(s_f, e_f + 1, step))[:9]

            best_frame: np.ndarray | None = None
            best_score = -1.0
            for f_idx in candidates:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok:
                    continue
                if mode == "middle":
                    best_frame = frame
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharpness > best_score:
                    best_score = sharpness
                    best_frame = frame

            if best_frame is None:
                paths.append(None)
                continue

            out_img = keyframes_dir / f"shot_{shot_id:04d}.jpg"
            cv2.imwrite(str(out_img), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            paths.append(str(out_img))
    finally:
        cap.release()
    return paths


def detect_shots(
    video_path: str | Path,
    *,
    detector: DetectorKind = "content",
    threshold: float = 27.0,
    min_shot_len_s: float = 1.0,
    keyframes_dir: str | Path | None = None,
    keyframe_mode: KeyframeMode = "middle",
) -> list[Shot]:
    """Detect contiguous shots in ``video_path`` and optionally extract keyframes."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")

    if detector == "histogram":
        ranges, fps, total_frames = _detect_with_histogram(
            src, threshold=threshold, min_shot_len_s=min_shot_len_s
        )
    elif detector in {"content", "adaptive"}:
        ranges, fps, total_frames = _detect_with_scenedetect(
            src, detector=detector, threshold=threshold, min_shot_len_s=min_shot_len_s
        )
    else:
        raise ValueError(f"Unknown shot detector: {detector!r}")

    key_paths: list[str | None]
    if keyframes_dir is not None and ranges:
        key_paths = _extract_keyframes(src, ranges, Path(keyframes_dir), mode=keyframe_mode)
    else:
        key_paths = [None] * len(ranges)

    shots = [
        Shot(
            shot_id=idx,
            start_s=round(s_t, 4),
            end_s=round(e_t, 4),
            start_frame=s_f,
            end_frame=e_f,
            keyframe_path=kp,
        )
        for idx, ((s_f, e_f, s_t, e_t), kp) in enumerate(zip(ranges, key_paths, strict=True))
    ]
    log.info(
        "Detected %d shot(s) in %s using %s detector (fps=%.2f, frames=%d)",
        len(shots),
        src.name,
        detector,
        fps,
        total_frames,
    )
    return shots


def save_shots_json(shots: list[Shot], out_path: str | Path) -> Path:
    """Serialize a list of :class:`Shot` objects to JSON."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.model_dump() for s in shots]
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dst


def load_shots_json(path: str | Path) -> list[Shot]:
    """Load and validate a list of :class:`Shot` objects from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Shot.model_validate(item) for item in raw]


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect shots and extract keyframes.")
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument(
        "--detector",
        choices=["content", "adaptive", "histogram"],
        default="content",
    )
    parser.add_argument("--threshold", type=float, default=27.0)
    parser.add_argument("--min-shot-len", type=float, default=1.0)
    parser.add_argument("--keyframes-dir", type=Path, default=None)
    parser.add_argument("--keyframe-mode", choices=["middle", "sharpest"], default="middle")
    parser.add_argument("--out", type=Path, required=True, help="Output shots JSON path")
    args = parser.parse_args(argv)

    shots = detect_shots(
        args.input,
        detector=args.detector,
        threshold=args.threshold,
        min_shot_len_s=args.min_shot_len,
        keyframes_dir=args.keyframes_dir,
        keyframe_mode=args.keyframe_mode,
    )
    save_shots_json(shots, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
