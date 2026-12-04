"""Phase P7 demo: generate highlights reel, debug HUD overlay, and 9:16 vertical reel."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from streamsense.config import REPO_ROOT
from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.logging_setup import setup_logging
from streamsense.schemas import (
    AudioEventSegment,
    AudioSegmentClass,
    Shot,
    ShotDescription,
    TrackPoint,
    TranscriptSegment,
)
from streamsense.video.highlights import assemble_highlight_reel, score_shots
from streamsense.video.shots import detect_shots

log = logging.getLogger("demo_p7")


def _synthesize_4shot_broadcast(out_path: Path, fps: int = 25) -> tuple[Path, list[TrackPoint]]:
    """Build a 12 s 1280x720 4-shot synthetic OTT sports/broadcast clip with moving subjects."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_vid = out_path.with_name(out_path.stem + "_raw.mp4")
    wav_path = out_path.with_name(out_path.stem + "_aud.wav")

    w, h = 1280, 720
    dur_s = 12.0
    total_frames = int(dur_s * fps)
    tracks: list[TrackPoint] = []

    writer = cv2.VideoWriter(
        str(raw_vid),
        cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
        float(fps),
        (w, h),
    )
    try:
        for f in range(total_frames):
            t_s = f / fps
            shot_id = min(3, int(t_s // 3.0))
            frame = np.full((h, w, 3), 24, dtype=np.uint8)
            for gx in range(160, w, 160):
                cv2.line(frame, (gx, 0), (gx, h), (40, 55, 40), 2)

            if shot_id == 0:
                cx, cy, speed = 340.0, 360.0, 12.0
                color = (90, 140, 200)
            elif shot_id == 1:
                local_f = f - 3 * fps
                cx = 220.0 + local_f * 11.5
                cy = 340.0 + 40.0 * float(np.sin(local_f * 0.25))
                speed = 290.0
                frame[:, :] = (32, 48 + (f % 3) * 18, 36)
                color = (60, 225, 255)
            elif shot_id == 2:
                cx, cy, speed = 920.0, 380.0, 18.0
                color = (130, 170, 110)
            else:
                local_f = f - 9 * fps
                cx = 1040.0 - local_f * 10.0
                cy = 350.0 + 35.0 * float(np.cos(local_f * 0.3))
                speed = 255.0
                frame[:, :] = (40, 35, 65 + (f % 3) * 15)
                color = (80, 180, 255)

            ix, iy = int(round(cx)), int(round(cy))
            cv2.rectangle(frame, (ix - 48, iy - 95), (ix + 48, iy + 95), color, -1)
            cv2.circle(frame, (ix, iy - 125), 34, (235, 215, 195), -1)
            cv2.putText(
                frame,
                f"SHOT {shot_id} | t={t_s:04.1f}s",
                (36, h - 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
            tracks.append(
                TrackPoint(
                    frame=f,
                    t=round(t_s, 4),
                    track_id=10 + shot_id,
                    cls_id=0,
                    cls="person",
                    conf=0.93,
                    xyxy=(cx - 48.0, cy - 150.0, cx + 48.0, cy + 95.0),
                    speed_px_s=speed,
                )
            )
            writer.write(frame)
    finally:
        writer.release()

    sr = 16000
    t = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    audio = np.zeros_like(t)
    audio[0 : 3 * sr] = 0.03 * np.sin(2.0 * np.pi * 220.0 * t[0 : 3 * sr])
    audio[3 * sr : 6 * sr] = 0.50 * np.sin(2.0 * np.pi * 440.0 * t[3 * sr : 6 * sr])
    audio[6 * sr : 9 * sr] = 0.04 * np.sin(2.0 * np.pi * 260.0 * t[6 * sr : 9 * sr])
    audio[9 * sr :] = 0.45 * np.sin(2.0 * np.pi * 520.0 * t[9 * sr :])
    sf.write(str(wav_path), audio, sr)

    run_ffmpeg(
        [
            "-i",
            str(raw_vid),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(out_path),
        ]
    )
    raw_vid.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    return out_path, tracks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=None, help="Optional input video path")
    p.add_argument("--target-duration", type=float, default=6.2)
    args = p.parse_args()

    setup_logging("INFO")
    out_dir = REPO_ROOT / "outputs" / "p7_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks: list[TrackPoint] | None = None
    if args.input is not None:
        sample_video = args.input
        shots = detect_shots(sample_video, keyframe_dir=out_dir / "keyframes")
    else:
        sample_video, tracks = _synthesize_4shot_broadcast(out_dir / "p7_source.mp4")
        shots = [
            Shot(
                shot_id=i,
                start_s=i * 3.0,
                end_s=(i + 1) * 3.0,
                start_frame=i * 75,
                end_frame=(i + 1) * 75 - 1,
            )
            for i in range(4)
        ]

    transcript = [
        TranscriptSegment(start_s=0.3, end_s=2.7, text="Players line up quietly.", lang="en"),
        TranscriptSegment(
            start_s=3.2,
            end_s=5.8,
            text="What an explosive sprint down the wing! Goal chance!",
            lang="en",
        ),
        TranscriptSegment(start_s=6.3, end_s=8.7, text="Steady possession in midfield.", lang="en"),
        TranscriptSegment(
            start_s=9.2,
            end_s=11.8,
            text="Counter-attack! Unbelievable save at the post!",
            lang="en",
        ),
    ]
    audio_events = [
        AudioEventSegment(
            start_s=3.1,
            end_s=5.9,
            label=AudioSegmentClass.APPLAUSE_CROWD,
            confidence=0.91,
            rms_db=-10.5,
        ),
        AudioEventSegment(
            start_s=9.1,
            end_s=11.9,
            label=AudioSegmentClass.APPLAUSE_CROWD,
            confidence=0.88,
            rms_db=-11.2,
        ),
    ]
    vlm_descs = [
        ShotDescription(shot_id=0, description="Static opening setup", importance=0.25),
        ShotDescription(shot_id=1, description="High-speed sprint and shot", importance=0.95),
        ShotDescription(shot_id=2, description="Slow midfield pass", importance=0.30),
        ShotDescription(shot_id=3, description="Climax counter-attack", importance=0.90),
    ]

    scores = score_shots(
        sample_video,
        shots,
        tracks=tracks,
        transcript=transcript,
        audio_events=audio_events,
        vlm_descriptions=vlm_descs,
        target_duration_s=args.target_duration,
    )
    res = assemble_highlight_reel(
        sample_video,
        shots,
        out_dir,
        scores=scores,
        tracks=tracks,
        crossfade_s=0.3,
        make_vertical=True,
        render_debug=True,
    )

    reel_info = probe_media(res.reel_path)
    vert_info = probe_media(res.vertical_reel_path) if res.vertical_reel_path else None
    summary = {
        "source_video": str(sample_video),
        "num_shots": len(shots),
        "selected_shot_ids": res.selected_shot_ids,
        "reel_path": res.reel_path,
        "reel_duration_s": reel_info.duration_s,
        "reel_resolution": f"{reel_info.width}x{reel_info.height}",
        "vertical_reel_path": res.vertical_reel_path,
        "vertical_resolution": f"{vert_info.width}x{vert_info.height}" if vert_info else None,
        "debug_overlay_path": res.debug_overlay_path,
        "scores": [s.model_dump() for s in res.scores],
    }
    (out_dir / "p7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
