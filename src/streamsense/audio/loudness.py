"""EBU R128 two-pass loudness normalisation via FFmpeg ``loudnorm``.

Why this design:
    * Broadcast and OTT platforms target EBU R128 (-23 LUFS +/- 0.5 LU) or ATSC A/85
      (-24 LKFS) so viewers do not scramble for the remote between titles or ads.
    * Single-pass ``loudnorm`` uses dynamic compression that can pump background music;
      two-pass ``loudnorm`` measures integrated loudness (I), true peak (TP), and LRA
      in pass 1, then applies linear gain + true-peak limiting in pass 2.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import LoudnessStats

log = logging.getLogger(__name__)

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def parse_loudnorm_json(stderr: str) -> dict[str, str]:
    """Extract the JSON statistics block emitted by FFmpeg ``loudnorm=print_format=json``."""
    match = _LOUDNORM_JSON_RE.search(stderr)
    if not match:
        raise ValueError("Could not locate loudnorm JSON block in FFmpeg output")
    data: dict[str, str] = json.loads(match.group(0))
    return data


def _safe_float(val: str | float | None, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f == float("-inf") or f == float("inf"):
        return default
    return f


def measure_loudness(
    media_path: str | Path,
    *,
    target_i: float = -23.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    timeout: float = 300.0,
) -> dict[str, str]:
    """Run pass 1 of EBU R128 measurement and return raw ``loudnorm`` JSON strings."""
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {src}")

    af = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    proc = run_ffmpeg(
        ["-loglevel", "info", "-i", str(src), "-vn", "-af", af, "-f", "null", "-"],
        timeout=timeout,
    )
    return parse_loudnorm_json(proc.stderr)


def normalize_loudness(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    target_i: float = -23.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    sample_rate: int = 48000,
    audio_bitrate: str = "192k",
    timeout: float = 600.0,
) -> LoudnessStats:
    """Two-pass EBU R128 loudness normalisation on an audio or audio+video file.

    For video files, the video stream is stream-copied (``-c:v copy``) while the
    audio stream is loudness-normalised and encoded as AAC (or PCM for ``.wav``).
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.exists():
        raise FileNotFoundError(f"Source media not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    has_video = info.video_codec is not None
    if info.audio_codec is None:
        raise ValueError(f"No audio stream found in {src}")

    measured = measure_loudness(
        src,
        target_i=target_i,
        target_tp=target_tp,
        target_lra=target_lra,
        timeout=timeout,
    )

    is_silent = measured.get("input_i", "").strip() == "-inf"
    two_pass = not is_silent

    is_wav = dst.suffix.lower() == ".wav"
    audio_codec_args = (
        ["-c:a", "pcm_s16le", "-ar", str(sample_rate)]
        if is_wav
        else ["-c:a", "aac", "-b:a", audio_bitrate, "-ar", str(sample_rate)]
    )

    if is_silent:
        log.warning("Input %s is digital silence (-inf LUFS); skipping linear loudnorm", src.name)
        cmd: list[str] = ["-i", str(src)]
        if has_video:
            cmd.extend(["-c:v", "copy"])
        cmd.extend([*audio_codec_args, str(dst)])
        run_ffmpeg(cmd, timeout=timeout)
        return LoudnessStats(
            input_i=-99.0,
            input_tp=-99.0,
            input_lra=0.0,
            input_thresh=-99.0,
            target_offset=0.0,
            target_i=target_i,
            two_pass_applied=False,
        )

    af = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={measured['input_i']}:"
        f"measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:"
        f"measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:"
        f"linear=true:print_format=json"
    )
    cmd = ["-loglevel", "info", "-i", str(src)]
    if has_video:
        cmd.extend(["-c:v", "copy"])
    cmd.extend(["-af", af, *audio_codec_args])
    if has_video and dst.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(dst))

    proc = run_ffmpeg(cmd, timeout=timeout)
    out_measured: dict[str, str] = {}
    try:
        out_measured = parse_loudnorm_json(proc.stderr)
    except ValueError:
        log.debug("Pass-2 loudnorm JSON not found in stderr; continuing without output metrics")

    stats = LoudnessStats(
        input_i=_safe_float(measured.get("input_i")),
        input_tp=_safe_float(measured.get("input_tp")),
        input_lra=_safe_float(measured.get("input_lra")),
        input_thresh=_safe_float(measured.get("input_thresh")),
        target_offset=_safe_float(measured.get("target_offset")),
        target_i=target_i,
        output_i=_safe_float(out_measured.get("output_i")) if "output_i" in out_measured else None,
        output_tp=(
            _safe_float(out_measured.get("output_tp")) if "output_tp" in out_measured else None
        ),
        output_lra=(
            _safe_float(out_measured.get("output_lra")) if "output_lra" in out_measured else None
        ),
        two_pass_applied=two_pass,
    )
    log.info(
        "Loudness normalised %s -> %s (in=%.2f LUFS, out=%s LUFS, target=%.1f LUFS)",
        src.name,
        dst.name,
        stats.input_i,
        f"{stats.output_i:.2f}" if stats.output_i is not None else "n/a",
        target_i,
    )
    return stats
