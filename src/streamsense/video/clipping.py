"""Video clipping utilities contrasting frame-accurate re-encode vs fast keyframe copy.

Why this design:
    * **Fast keyframe cut (``accurate=False``)**: places ``-ss`` before ``-i`` and uses
      ``-c copy``. Practically instant (no decode/encode) and lossless, but the cut
      start snaps to the nearest preceding I-frame (GOP boundary, often every 1-5 s),
      which can leave stray frames from the previous shot.
    * **Frame-accurate cut (``accurate=True``)**: decodes and re-encodes with
      ``libx264`` so the clip begins and ends on the exact requested timestamp.
      Used for highlight reels and ML sample extraction where clean boundaries matter.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from streamsense.io.ffmpeg_ops import cut
from streamsense.schemas import Shot

log = logging.getLogger(__name__)


def cut_accurate(
    video_path: str | Path,
    out_path: str | Path,
    start_s: float,
    end_s: float,
    *,
    crf: int = 21,
) -> Path:
    """Frame-accurate clip extraction via decode + libx264 re-encode."""
    return cut(video_path, out_path, start_s, end_s, accurate=True, crf=crf)


def cut_fast(
    video_path: str | Path,
    out_path: str | Path,
    start_s: float,
    end_s: float,
) -> Path:
    """Fast stream-copy clip extraction (snaps to nearest keyframe)."""
    return cut(video_path, out_path, start_s, end_s, accurate=False)


def extract_clip(
    video_path: str | Path,
    out_path: str | Path,
    start_s: float,
    end_s: float,
    *,
    accurate: bool = True,
    crf: int = 21,
) -> Path:
    """Extract a single clip using either accurate re-encode or fast stream copy."""
    if accurate:
        return cut_accurate(video_path, out_path, start_s, end_s, crf=crf)
    return cut_fast(video_path, out_path, start_s, end_s)


def extract_shot_clips(
    video_path: str | Path,
    shots: Sequence[Shot],
    out_dir: str | Path,
    *,
    accurate: bool = True,
    crf: int = 21,
) -> list[Path]:
    """Cut each shot in ``shots`` into ``out_dir/shot_XXXX.mp4``."""
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for shot in shots:
        if shot.end_s <= shot.start_s:
            continue
        clip_path = dst_dir / f"shot_{shot.shot_id:04d}.mp4"
        extract_clip(
            video_path,
            clip_path,
            shot.start_s,
            shot.end_s,
            accurate=accurate,
            crf=crf,
        )
        outputs.append(clip_path)
    log.info("Extracted %d shot clip(s) into %s (accurate=%s)", len(outputs), dst_dir, accurate)
    return outputs
