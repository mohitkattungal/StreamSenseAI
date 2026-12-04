"""Multimodal highlight scoring, crossfaded reel assembly, debug HUD, and 9:16 export.

Why this design:
    * Single-cue highlight detectors fail in OTT content (e.g., loud credits music
      without visual action, or static wide camera angles during an exciting goal
      call). Combining five orthogonal signals—visual motion, audio energy,
      object/track activity, speech excitement, and VLM importance—gives robust
      ranking with YAML-tunable weights.
    * Assembled reels chain FFmpeg ``xfade`` + ``acrossfade`` (0.3 s) transitions so
      audio never clicks across cuts while A/V stays locked in sync, and optionally
      render a diagnostic overlay video showing per-shot signal bars.
"""

from __future__ import annotations

import logging
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from streamsense.config import load_config
from streamsense.io.ffmpeg_ops import concat, extract_audio, run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import (
    AudioEventSegment,
    AudioSegmentClass,
    HighlightReelResult,
    Shot,
    ShotDescription,
    ShotHighlightScore,
    TrackPoint,
    TranscriptSegment,
)
from streamsense.video.clipping import cut_accurate
from streamsense.video.reframe import reframe_video

log = logging.getLogger(__name__)

_DEFAULT_WEIGHTS: dict[str, float] = {
    "motion": 0.25,
    "audio_energy": 0.25,
    "object_activity": 0.20,
    "speech_excitement": 0.15,
    "vlm_score": 0.15,
}


def _minmax_norm(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-8:
        return [0.0 if hi <= 1e-8 else 0.5 for _ in values]
    return [round(float((v - lo) / (hi - lo)), 4) for v in values]


def _compute_shot_motion(
    video_path: Path, shots: Sequence[Shot], sample_fps: float = 5.0
) -> list[float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for motion scoring: {video_path}")

    raw_motion: list[float] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        step = max(1, int(round(fps / max(sample_fps, 0.5))))
        for shot in shots:
            start_f = max(0, shot.start_frame)
            end_f = max(start_f + 1, shot.end_frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            prev_gray: np.ndarray | None = None
            diffs: list[float] = []
            f_idx = start_f
            while f_idx <= end_f:
                ok, frame = cap.read()
                if not ok:
                    break
                if (f_idx - start_f) % step == 0:
                    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        diffs.append(float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0)
                    prev_gray = gray
                f_idx += 1
            raw_motion.append(float(np.mean(diffs)) if diffs else 0.0)
    finally:
        cap.release()
    return raw_motion


def _compute_shot_audio_energy(wav_path: Path | None, shots: Sequence[Shot]) -> list[float]:
    if wav_path is None or not wav_path.exists():
        return [0.0 for _ in shots]

    import soundfile as sf

    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    energies: list[float] = []
    total_len = len(samples)
    for shot in shots:
        s_idx = max(0, min(total_len, int(round(shot.start_s * sr))))
        e_idx = max(s_idx + 1, min(total_len, int(round(shot.end_s * sr))))
        seg = samples[s_idx:e_idx]
        if seg.size == 0:
            energies.append(0.0)
            continue
        rms = float(np.sqrt(np.mean(seg**2)))
        # Combine average RMS with burst peak energy (captures cheers/exclamations).
        hop = max(1, int(0.05 * sr))
        trim_len = (seg.size // hop) * hop
        if trim_len >= hop:
            frames = seg[:trim_len].reshape(-1, hop)
            frame_rms = np.sqrt(np.mean(frames**2, axis=1))
            peak_p95 = float(np.percentile(frame_rms, 95))
            energies.append(0.6 * rms + 0.4 * peak_p95)
        else:
            energies.append(rms)
    return energies


def _compute_shot_object_activity(
    shots: Sequence[Shot],
    tracks: Sequence[TrackPoint] | None,
) -> list[float]:
    if not tracks:
        return [0.0 for _ in shots]

    activity: list[float] = []
    for shot in shots:
        pts = [p for p in tracks if shot.start_s <= p.t <= shot.end_s]
        if not pts:
            activity.append(0.0)
            continue
        mean_speed = float(np.mean([p.speed_px_s for p in pts]))
        unique_ids = len({p.track_id for p in pts})
        activity.append(mean_speed + 25.0 * unique_ids)
    return activity


def _compute_shot_speech_excitement(
    shots: Sequence[Shot],
    transcript: Sequence[TranscriptSegment] | None,
    audio_events: Sequence[AudioEventSegment] | None,
) -> list[float]:
    scores: list[float] = []
    for shot in shots:
        dur = max(shot.duration_s, 0.25)
        val = 0.0
        if transcript:
            words = 0
            exclaim = 0
            for seg in transcript:
                ov = min(shot.end_s, seg.end_s) - max(shot.start_s, seg.start_s)
                if ov > 0:
                    seg_dur = max(seg.end_s - seg.start_s, 0.2)
                    frac = ov / seg_dur
                    toks = re.findall(r"\S+", seg.text)
                    words += int(round(len(toks) * frac))
                    exclaim += seg.text.count("!") + seg.text.count("?")
            wps = words / dur
            val += wps + 0.8 * exclaim

        if audio_events:
            applause_dur = 0.0
            for ev in audio_events:
                if ev.label == AudioSegmentClass.APPLAUSE_CROWD:
                    ov = min(shot.end_s, ev.end_s) - max(shot.start_s, ev.start_s)
                    if ov > 0:
                        applause_dur += ov
            val += 3.0 * (applause_dur / dur)

        scores.append(val)
    return scores


def score_shots(
    video_path: str | Path,
    shots: Sequence[Shot],
    *,
    audio_wav_path: str | Path | None = None,
    tracks: Sequence[TrackPoint] | None = None,
    transcript: Sequence[TranscriptSegment] | None = None,
    audio_events: Sequence[AudioEventSegment] | None = None,
    vlm_descriptions: Sequence[ShotDescription] | None = None,
    weights: Mapping[str, float] | None = None,
    target_duration_s: float | None = None,
) -> list[ShotHighlightScore]:
    """Compute the 5-signal highlight score per shot and mark top shots within budget."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    if not shots:
        return []

    cfg = load_config()
    raw_weights = dict(weights or cfg.highlights.weights or _DEFAULT_WEIGHTS)
    w_sum = sum(max(0.0, float(v)) for v in raw_weights.values()) or 1.0
    norm_w = {k: max(0.0, float(v)) / w_sum for k, v in raw_weights.items()}
    budget_s = float(
        target_duration_s if target_duration_s is not None else cfg.highlights.target_duration_s
    )

    tmp_wav: Path | None = None
    wav_to_use: Path | None = Path(audio_wav_path) if audio_wav_path else None
    if wav_to_use is None:
        info = probe_media(src)
        if info.audio_codec is not None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            wav_to_use = extract_audio(src, tmp_wav, sr=16000, mono=True)

    try:
        motion_raw = _compute_shot_motion(src, shots)
        audio_raw = _compute_shot_audio_energy(wav_to_use, shots)
        obj_raw = _compute_shot_object_activity(shots, tracks)
        speech_raw = _compute_shot_speech_excitement(shots, transcript, audio_events)
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)

    motion_n = _minmax_norm(motion_raw)
    audio_n = _minmax_norm(audio_raw)
    obj_n = _minmax_norm(obj_raw)
    speech_n = _minmax_norm(speech_raw)

    vlm_by_shot = {
        d.shot_id: float(np.clip(d.importance, 0.0, 1.0)) for d in (vlm_descriptions or [])
    }

    scored: list[ShotHighlightScore] = []
    for idx, shot in enumerate(shots):
        vlm_s = vlm_by_shot.get(shot.shot_id, 0.5)
        total = (
            norm_w.get("motion", 0.0) * motion_n[idx]
            + norm_w.get("audio_energy", 0.0) * audio_n[idx]
            + norm_w.get("object_activity", 0.0) * obj_n[idx]
            + norm_w.get("speech_excitement", 0.0) * speech_n[idx]
            + norm_w.get("vlm_score", 0.0) * vlm_s
        )
        scored.append(
            ShotHighlightScore(
                shot_id=shot.shot_id,
                start_s=shot.start_s,
                end_s=shot.end_s,
                motion=motion_n[idx],
                audio_energy=audio_n[idx],
                object_activity=obj_n[idx],
                speech_excitement=speech_n[idx],
                vlm_score=round(vlm_s, 4),
                total_score=round(float(np.clip(total, 0.0, 1.0)), 4),
                selected=False,
            )
        )

    # Greedy selection by highest total_score while staying within budget_s.
    ranked_indices = sorted(range(len(scored)), key=lambda i: scored[i].total_score, reverse=True)
    accum_s = 0.0
    selected_indices: set[int] = set()
    for i in ranked_indices:
        dur = max(0.0, scored[i].end_s - scored[i].start_s)
        if not selected_indices or accum_s + dur <= budget_s:
            selected_indices.add(i)
            accum_s += dur
        if accum_s >= budget_s:
            break

    return [
        s.model_copy(update={"selected": idx in selected_indices}) for idx, s in enumerate(scored)
    ]


def _concat_with_crossfade(
    clip_paths: Sequence[Path],
    clip_durations: Sequence[float],
    out_path: Path,
    *,
    has_audio: bool,
    crossfade_s: float = 0.3,
    crf: int = 21,
) -> Path:
    if len(clip_paths) == 1:
        return concat(clip_paths, out_path, reencode=False)

    min_dur = min(clip_durations)
    if not has_audio or crossfade_s <= 0.0 or min_dur < crossfade_s * 2.2:
        return concat(clip_paths, out_path, reencode=True, crf=crf)

    args: list[str] = []
    for p in clip_paths:
        args.extend(["-i", str(p)])

    filter_parts: list[str] = []
    # Normalize audio format before acrossfade to avoid sample-rate/layout mismatch.
    for i in range(len(clip_paths)):
        filter_parts.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
        filter_parts.append(
            f"[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
        )

    cum_dur = clip_durations[0]
    prev_v = "v0"
    prev_a = "a0"
    for i in range(1, len(clip_paths)):
        offset = max(0.0, cum_dur - crossfade_s)
        out_v = f"vx{i}" if i < len(clip_paths) - 1 else "vout"
        out_a = f"ax{i}" if i < len(clip_paths) - 1 else "aout"
        filter_parts.append(
            f"[{prev_v}][v{i}]xfade=transition=fade:duration={crossfade_s:.3f}:offset={offset:.3f}[{out_v}]"
        )
        filter_parts.append(
            f"[{prev_a}][a{i}]acrossfade=d={crossfade_s:.3f}:c1=tri:c2=tri[{out_a}]"
        )
        cum_dur += clip_durations[i] - crossfade_s
        prev_v = out_v
        prev_a = out_a

    args.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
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
            "160k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    )
    run_ffmpeg(args)
    return out_path


def render_debug_overlay(
    reel_path: str | Path,
    selected_scores: Sequence[ShotHighlightScore],
    out_path: str | Path,
    *,
    crossfade_s: float = 0.3,
    crf: int = 22,
) -> Path:
    """Render per-shot highlight score bars onto the assembled highlight reel."""
    src = Path(reel_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open reel for debug overlay: {src}")

    # Map reel-relative time [cum_start, cum_end] to each selected ShotHighlightScore.
    windows: list[tuple[float, float, ShotHighlightScore]] = []
    cursor = 0.0
    for idx, sc in enumerate(selected_scores):
        dur = max(0.05, sc.end_s - sc.start_s)
        step = dur - (crossfade_s if idx < len(selected_scores) - 1 else 0.0)
        windows.append((cursor, cursor + max(0.05, step), sc))
        cursor += max(0.05, step)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp_vid = Path(tf.name)

    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0

        writer = cv2.VideoWriter(
            str(tmp_vid),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
            fps,
            (w, h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write debug video to {tmp_vid}")
        try:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_idx / fps
                active = windows[-1][2] if windows else None
                for ws, we, sc in windows:
                    if ws <= t < we:
                        active = sc
                        break

                if active is not None:
                    box_w = min(290, w - 16)
                    box_h = 128
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (18, 22, 28), -1)
                    frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0)

                    cv2.putText(
                        frame,
                        f"Shot {active.shot_id} | Score {active.total_score:.2f} | t={t:.1f}s",
                        (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    bars = [
                        ("MOT", active.motion, (60, 210, 255)),
                        ("AUD", active.audio_energy, (80, 220, 120)),
                        ("OBJ", active.object_activity, (255, 190, 60)),
                        ("SPC", active.speech_excitement, (220, 120, 255)),
                        ("VLM", active.vlm_score, (255, 110, 110)),
                    ]
                    for b_i, (lbl, val, color) in enumerate(bars):
                        y = 46 + b_i * 17
                        cv2.putText(
                            frame,
                            lbl,
                            (16, y + 6),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (215, 215, 215),
                            1,
                            cv2.LINE_AA,
                        )
                        bar_x = 58
                        max_bar = max(40, box_w - 105)
                        cv2.rectangle(
                            frame, (bar_x, y - 4), (bar_x + max_bar, y + 7), (65, 65, 65), -1
                        )
                        fill_w = int(round(max_bar * np.clip(val, 0.0, 1.0)))
                        if fill_w > 0:
                            cv2.rectangle(frame, (bar_x, y - 4), (bar_x + fill_w, y + 7), color, -1)
                        cv2.putText(
                            frame,
                            f"{val:.2f}",
                            (bar_x + max_bar + 6, y + 6),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.36,
                            (240, 240, 240),
                            1,
                            cv2.LINE_AA,
                        )
                writer.write(frame)
                frame_idx += 1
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
        cap.release()
        tmp_vid.unlink(missing_ok=True)

    return dst


def assemble_highlight_reel(
    video_path: str | Path,
    shots: Sequence[Shot],
    out_dir: str | Path,
    *,
    scores: Sequence[ShotHighlightScore] | None = None,
    audio_wav_path: str | Path | None = None,
    tracks: Sequence[TrackPoint] | None = None,
    transcript: Sequence[TranscriptSegment] | None = None,
    audio_events: Sequence[AudioEventSegment] | None = None,
    vlm_descriptions: Sequence[ShotDescription] | None = None,
    target_duration_s: float | None = None,
    crossfade_s: float = 0.3,
    make_vertical: bool = True,
    render_debug: bool = True,
) -> HighlightReelResult:
    """Score shots, assemble the crossfaded 16:9 reel, debug overlay, and 9:16 vertical reel."""
    src = Path(video_path)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    computed_scores = (
        list(scores)
        if scores is not None
        else score_shots(
            src,
            shots,
            audio_wav_path=audio_wav_path,
            tracks=tracks,
            transcript=transcript,
            audio_events=audio_events,
            vlm_descriptions=vlm_descriptions,
            target_duration_s=target_duration_s,
        )
    )
    if not computed_scores:
        raise ValueError("Cannot assemble highlight reel from empty shots/scores")

    selected = sorted([s for s in computed_scores if s.selected], key=lambda s: s.start_s)
    if not selected:
        selected = [max(computed_scores, key=lambda s: s.total_score)]

    shot_map = {s.shot_id: s for s in shots}
    info = probe_media(src)
    has_audio = info.audio_codec is not None

    reel_path = dst_dir / "highlights.mp4"
    with tempfile.TemporaryDirectory() as tmp_clips:
        clips_dir = Path(tmp_clips)
        clip_paths: list[Path] = []
        clip_durations: list[float] = []
        for idx, sc in enumerate(selected):
            clip_out = clips_dir / f"hl_{idx:03d}.mp4"
            cut_accurate(src, clip_out, sc.start_s, sc.end_s)
            clip_paths.append(clip_out)
            clip_durations.append(max(0.05, sc.end_s - sc.start_s))

        _concat_with_crossfade(
            clip_paths,
            clip_durations,
            reel_path,
            has_audio=has_audio,
            crossfade_s=crossfade_s,
        )

    debug_path_str: str | None = None
    if render_debug:
        debug_path = dst_dir / "highlights_debug.mp4"
        render_debug_overlay(reel_path, selected, debug_path, crossfade_s=crossfade_s)
        debug_path_str = str(debug_path)

    vertical_path_str: str | None = None
    if make_vertical:
        vertical_path = dst_dir / "highlights_9x16.mp4"
        # Shift tracks to reel-relative time for accurate person tracking in vertical crop.
        remapped_tracks: list[TrackPoint] = []
        if tracks:
            cursor = 0.0
            for idx, sc in enumerate(selected):
                dur = sc.end_s - sc.start_s
                for tp in tracks:
                    if sc.start_s <= tp.t <= sc.end_s:
                        rel_t = cursor + (tp.t - sc.start_s)
                        fps = info.fps or 25.0
                        remapped_tracks.append(
                            tp.model_copy(
                                update={"t": round(rel_t, 4), "frame": int(round(rel_t * fps))}
                            )
                        )
                step = dur - (crossfade_s if idx < len(selected) - 1 and has_audio else 0.0)
                cursor += max(0.05, step)

        selected_shots: list[Shot] = []
        cursor_s = 0.0
        fps = info.fps or 25.0
        for idx, sc in enumerate(selected):
            orig = shot_map.get(sc.shot_id)
            dur = sc.end_s - sc.start_s
            step = dur - (crossfade_s if idx < len(selected) - 1 and has_audio else 0.0)
            selected_shots.append(
                Shot(
                    shot_id=sc.shot_id,
                    start_s=cursor_s,
                    end_s=cursor_s + max(0.05, step),
                    start_frame=int(round(cursor_s * fps)),
                    end_frame=int(round((cursor_s + max(0.05, step)) * fps)),
                    keyframe_path=orig.keyframe_path if orig else None,
                )
            )
            cursor_s += max(0.05, step)

        reframe_video(
            reel_path,
            vertical_path,
            tracks=remapped_tracks or None,
            shots=selected_shots,
        )
        vertical_path_str = str(vertical_path)

    reel_info = probe_media(reel_path)
    log.info(
        "Assembled highlight reel (%d/%d shots, %.2fs) -> %s",
        len(selected),
        len(computed_scores),
        reel_info.duration_s,
        reel_path,
    )
    return HighlightReelResult(
        reel_path=str(reel_path),
        vertical_reel_path=vertical_path_str,
        debug_overlay_path=debug_path_str,
        total_duration_s=round(reel_info.duration_s, 3),
        selected_shot_ids=[s.shot_id for s in selected],
        scores=computed_scores,
    )
