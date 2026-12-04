"""Tests for Phase P7: highlight scoring, crossfaded reel assembly, and 9:16 reframing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import (
    AudioEventSegment,
    AudioSegmentClass,
    Shot,
    ShotDescription,
    TrackPoint,
    TranscriptSegment,
)
from streamsense.video.highlights import assemble_highlight_reel, score_shots
from streamsense.video.reframe import reframe_video, smooth_crop_trajectory


def _make_multishot_av(out_path: Path, fps: int = 20) -> tuple[Path, list[Shot]]:
    """Generate a 3-shot 640x360 6.0s video with distinct motion/audio per shot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_vid = out_path.with_name(out_path.stem + "_raw.mp4")
    wav_path = out_path.with_name(out_path.stem + "_aud.wav")

    w, h = 640, 360
    writer = cv2.VideoWriter(
        str(raw_vid),
        cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
        float(fps),
        (w, h),
    )
    total_frames = fps * 6
    try:
        for f in range(total_frames):
            frame = np.full((h, w, 3), 25, dtype=np.uint8)
            if f < fps * 2:
                # Shot 0 (0-2s): calm static box at left
                cv2.rectangle(frame, (80, 120), (150, 240), (70, 120, 180), -1)
            elif f < fps * 4:
                # Shot 1 (2-4s): fast-moving bright subject + flashing background
                cx = 120 + int((f - fps * 2) * 11)
                frame[:, :] = (30 + (f % 4) * 20, 40, 60)
                cv2.circle(frame, (min(w - 40, cx), 180), 42, (60, 230, 255), -1)
            else:
                # Shot 2 (4-6s): slow box on right
                cx = 480 + (f % 3)
                cv2.rectangle(frame, (cx - 30, 130), (cx + 30, 230), (120, 180, 90), -1)
            writer.write(frame)
    finally:
        writer.release()

    sr = 16000
    t = np.linspace(0.0, 6.0, int(6.0 * sr), endpoint=False, dtype=np.float32)
    audio = np.zeros_like(t)
    # Shot 0 quiet hum, Shot 1 loud burst, Shot 2 quiet hum
    audio[: 2 * sr] = 0.03 * np.sin(2.0 * np.pi * 220.0 * t[: 2 * sr])
    audio[2 * sr : 4 * sr] = 0.55 * np.sin(2.0 * np.pi * 440.0 * t[2 * sr : 4 * sr])
    audio[4 * sr :] = 0.04 * np.sin(2.0 * np.pi * 330.0 * t[4 * sr :])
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
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_path),
        ]
    )
    raw_vid.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    shots = [
        Shot(shot_id=0, start_s=0.0, end_s=2.0, start_frame=0, end_frame=fps * 2 - 1),
        Shot(shot_id=1, start_s=2.0, end_s=4.0, start_frame=fps * 2, end_frame=fps * 4 - 1),
        Shot(shot_id=2, start_s=4.0, end_s=6.0, start_frame=fps * 4, end_frame=fps * 6 - 1),
    ]
    return out_path, shots


def test_smooth_crop_trajectory_reduces_jitter_and_snaps_on_cuts() -> None:
    # Oscillating noisy centers around x=180 for frames 0..29, then jump to x=500 at frame 30
    rng = np.random.default_rng(7)
    seg1 = 180.0 + rng.normal(0.0, 28.0, size=30)
    seg2 = 500.0 + rng.normal(0.0, 22.0, size=30)
    raw = list(np.concatenate([seg1, seg2]))

    smoothed, jitter_ratio = smooth_crop_trajectory(
        raw,
        fps=25.0,
        cut_frames={30},
        ema_alpha=0.12,
        max_pan_speed_px_s=180.0,
    )
    assert len(smoothed) == len(raw)
    assert jitter_ratio > 0.5
    # Verify exact snap on cut frame 30 (does not drag from ~180)
    assert abs(float(smoothed[30]) - float(raw[30])) < 1e-3


@pytest.mark.needs_ffmpeg
def test_reframe_video_tracks_subject_to_9x16(tmp_path: Path) -> None:
    vid_path, shots = _make_multishot_av(tmp_path / "src.mp4", fps=20)
    # Provide explicit TrackPoints sliding from x=160 to x=520
    tracks = [
        TrackPoint(
            frame=f,
            t=f / 20.0,
            track_id=1,
            cls_id=0,
            cls="person",
            conf=0.92,
            xyxy=(140.0 + f * 3.0, 100.0, 200.0 + f * 3.0, 280.0),
            speed_px_s=60.0,
        )
        for f in range(120)
    ]

    res = reframe_video(
        vid_path,
        tmp_path / "vertical.mp4",
        tracks=tracks,
        shots=shots,
        target_aspect=(9, 16),
    )
    assert Path(res.output_path).exists()
    assert res.target_width < res.target_height
    assert abs((res.target_width / res.target_height) - (9.0 / 16.0)) < 0.02
    assert res.num_frames == 120
    assert res.mean_crop_center_x > 250.0

    info = probe_media(res.output_path)
    assert info.width == res.target_width
    assert info.height == res.target_height
    assert info.audio_codec is not None


@pytest.mark.needs_ffmpeg
def test_score_shots_and_assemble_highlight_reel(tmp_path: Path) -> None:
    vid_path, shots = _make_multishot_av(tmp_path / "match.mp4", fps=20)
    tracks = [
        TrackPoint(
            frame=f,
            t=f / 20.0,
            track_id=1,
            cls_id=0,
            cls="person",
            conf=0.9,
            xyxy=(250.0, 120.0, 320.0, 260.0),
            speed_px_s=180.0 if 2.0 <= f / 20.0 <= 4.0 else 5.0,
        )
        for f in range(120)
    ]
    transcript = [
        TranscriptSegment(start_s=0.2, end_s=1.8, text="Players warm up quietly.", lang="en"),
        TranscriptSegment(
            start_s=2.1,
            end_s=3.9,
            text="Incredible sprint and goal! What a strike!",
            lang="en",
        ),
        TranscriptSegment(start_s=4.2, end_s=5.8, text="Slow replay on the wing.", lang="en"),
    ]
    audio_events = [
        AudioEventSegment(
            start_s=2.2,
            end_s=3.8,
            label=AudioSegmentClass.APPLAUSE_CROWD,
            confidence=0.9,
            rms_db=-10.0,
        )
    ]
    vlm_descs = [
        ShotDescription(shot_id=0, description="Calm warmup", importance=0.2),
        ShotDescription(shot_id=1, description="Goal celebration", importance=0.95),
        ShotDescription(shot_id=2, description="Replay walk", importance=0.35),
    ]

    scores = score_shots(
        vid_path,
        shots,
        tracks=tracks,
        transcript=transcript,
        audio_events=audio_events,
        vlm_descriptions=vlm_descs,
        target_duration_s=4.2,
    )
    assert len(scores) == 3
    # Shot 1 has peak motion, audio, track speed, excited speech, applause & VLM importance
    top = max(scores, key=lambda s: s.total_score)
    assert top.shot_id == 1
    assert top.selected is True
    assert sum(s.end_s - s.start_s for s in scores if s.selected) <= 4.2

    res = assemble_highlight_reel(
        vid_path,
        shots,
        tmp_path / "reel_out",
        scores=scores,
        tracks=tracks,
        crossfade_s=0.3,
        make_vertical=True,
        render_debug=True,
    )
    assert Path(res.reel_path).exists()
    assert res.debug_overlay_path and Path(res.debug_overlay_path).exists()
    assert res.vertical_reel_path and Path(res.vertical_reel_path).exists()

    reel_info = probe_media(res.reel_path)
    vert_info = probe_media(res.vertical_reel_path)
    assert reel_info.duration_s > 1.5
    assert reel_info.audio_codec is not None
    assert vert_info.width is not None and vert_info.height is not None
    assert vert_info.width < vert_info.height
