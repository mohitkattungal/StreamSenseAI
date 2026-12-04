"""Media probing wrapper around ``ffprobe`` returning a typed :class:`MediaInfo`.

Why this design:
    * Downstream stages (proxy generation, shot detection, transcoding, dubbing)
      need reliable stream metadata (fps, resolution, audio channels, VFR flag)
      before building FFmpeg filtergraphs.
    * Detecting Variable Frame Rate (VFR) early by comparing nominal ``r_frame_rate``
      against average ``avg_frame_rate`` avoids subtle audio/video drift when cutting
      or aligning frame indices to timestamps.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from streamsense.schemas import MediaInfo

log = logging.getLogger(__name__)

VFR_RELATIVE_TOLERANCE = 0.02  # >2% divergence between r_frame_rate and avg_frame_rate


class ProbeError(RuntimeError):
    """Raised when ``ffprobe`` fails or returns invalid metadata."""


def _parse_fraction(raw: str | None) -> float | None:
    """Parse an ffprobe rational string such as ``'30000/1001'`` into a float."""
    if not raw or raw in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None
    if frac <= 0:
        return None
    return float(frac)


def detect_vfr(
    r_fps: float | None,
    avg_fps: float | None,
    *,
    tolerance: float = VFR_RELATIVE_TOLERANCE,
) -> bool:
    """Flag variable frame rate when nominal and average fps diverge beyond ``tolerance``."""
    if r_fps is None or avg_fps is None or r_fps <= 0 or avg_fps <= 0:
        return False
    return abs(avg_fps - r_fps) / max(r_fps, 1e-6) > tolerance


def parse_probe_json(payload: dict[str, Any], path: str | Path) -> MediaInfo:
    """Convert raw ``ffprobe -show_streams -show_format -of json`` output to :class:`MediaInfo`."""
    fmt = payload.get("format", {})
    streams: list[dict[str, Any]] = payload.get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    r_fps = _parse_fraction(video_stream.get("r_frame_rate")) if video_stream else None
    avg_fps = _parse_fraction(video_stream.get("avg_frame_rate")) if video_stream else None
    fps = avg_fps or r_fps
    is_vfr = detect_vfr(r_fps, avg_fps)

    duration_raw = (
        fmt.get("duration") or (video_stream or audio_stream or {}).get("duration") or 0.0
    )
    bitrate_raw = fmt.get("bit_rate")

    return MediaInfo(
        path=str(path),
        container=str(fmt.get("format_name", "unknown")),
        duration_s=max(0.0, float(duration_raw)),
        bitrate_bps=int(bitrate_raw) if bitrate_raw is not None else None,
        num_streams=len(streams),
        video_codec=video_stream.get("codec_name") if video_stream else None,
        width=int(video_stream["width"]) if video_stream and video_stream.get("width") else None,
        height=int(video_stream["height"]) if video_stream and video_stream.get("height") else None,
        fps=round(fps, 4) if fps is not None else None,
        r_fps=round(r_fps, 4) if r_fps is not None else None,
        avg_fps=round(avg_fps, 4) if avg_fps is not None else None,
        is_vfr=is_vfr,
        pix_fmt=video_stream.get("pix_fmt") if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        sample_rate=(
            int(audio_stream["sample_rate"])
            if audio_stream and audio_stream.get("sample_rate")
            else None
        ),
        channels=(
            int(audio_stream["channels"]) if audio_stream and audio_stream.get("channels") else None
        ),
    )


def probe_media(path: str | Path, *, timeout: float = 30.0) -> MediaInfo:
    """Run ``ffprobe`` on ``path`` and return a validated :class:`MediaInfo`."""
    media_path = Path(path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    if shutil.which("ffprobe") is None:
        raise ProbeError("ffprobe binary not found on PATH")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(media_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(f"ffprobe timed out after {timeout}s on {media_path}") from exc
    except subprocess.CalledProcessError as exc:
        raise ProbeError(f"ffprobe failed on {media_path}: {exc.stderr.strip()}") from exc

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"ffprobe returned invalid JSON for {media_path}") from exc

    info = parse_probe_json(payload, media_path)
    if info.is_vfr:
        log.warning(
            "VFR detected in %s (r_fps=%.3f, avg_fps=%.3f); consider transcoding to CFR",
            media_path.name,
            info.r_fps or 0.0,
            info.avg_fps or 0.0,
        )
    return info


def format_media_table(info: MediaInfo) -> str:
    """Format a :class:`MediaInfo` into an aligned ASCII key-value table."""
    res = f"{info.width}x{info.height}" if info.width and info.height else "-"
    rows = [
        ("File", Path(info.path).name),
        ("Container", info.container),
        ("Duration (s)", f"{info.duration_s:.3f}"),
        ("Bitrate (kbps)", f"{info.bitrate_bps / 1000:.1f}" if info.bitrate_bps else "-"),
        ("Streams", str(info.num_streams)),
        ("Video codec", info.video_codec or "-"),
        ("Resolution", res),
        ("FPS (avg / r)", f"{info.avg_fps or '-'} / {info.r_fps or '-'}"),
        ("VFR", "YES" if info.is_vfr else "no"),
        ("Pixel format", info.pix_fmt or "-"),
        ("Audio codec", info.audio_codec or "-"),
        ("Sample rate", f"{info.sample_rate} Hz" if info.sample_rate else "-"),
        ("Channels", str(info.channels) if info.channels else "-"),
    ]
    key_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    border = f"+-{'-' * key_w}-+-{'-' * val_w}-+"
    lines = [border]
    for k, v in rows:
        lines.append(f"| {k:<{key_w}} | {v:<{val_w}} |")
    lines.append(border)
    return "\n".join(lines)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a media file using ffprobe.")
    parser.add_argument("input", type=Path, help="Path to video or audio file")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of ASCII table")
    args = parser.parse_args(argv)
    info = probe_media(args.input)
    out = info.model_dump_json(indent=2) if args.json else format_media_table(info)
    sys.stdout.write(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
