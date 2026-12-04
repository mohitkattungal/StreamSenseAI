"""Safe FFmpeg subprocess wrappers for common media operations.

Why this design:
    * Wrapping FFmpeg via ``subprocess.run`` with explicit timeouts, stderr capture,
      and typed exceptions avoids opaque wrapper failures and keeps exact CLI flags
      transparent and inspectable in logs.
    * Every function creates parent output directories automatically and validates
      inputs/time bounds before spawning a process.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)


class FFmpegError(RuntimeError):
    """Raised when an FFmpeg invocation fails or the binary is unavailable."""


class FFmpegTimeoutError(FFmpegError):
    """Raised when an FFmpeg subprocess exceeds its configured timeout."""


def _ensure_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise FFmpegError("ffmpeg binary not found on PATH")
    return binary


def run_ffmpeg(
    args: Sequence[str],
    *,
    timeout: float = 600.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute ``ffmpeg`` with safe defaults, timeout, and stderr capture.

    Args:
        args: Arguments passed after ``ffmpeg -y -hide_banner -loglevel error`` unless
            ``-loglevel`` is already present in ``args``.
        timeout: Maximum wall-clock seconds before terminating the process.
        check: Raise :class:`FFmpegError` on non-zero return code.
    """
    _ensure_ffmpeg()
    prefix = ["ffmpeg", "-y", "-hide_banner"]
    if "-loglevel" not in args and "-v" not in args:
        prefix.extend(["-loglevel", "error"])
    cmd_args = list(args)
    if "libx264" in cmd_args and "-threads" not in cmd_args and len(cmd_args) >= 2:
        cmd_args = [*cmd_args[:-1], "-threads", "2", cmd_args[-1]]
    cmd = [*prefix, *cmd_args]
    log.debug("Running FFmpeg: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegTimeoutError(f"FFmpeg timed out after {timeout:.1f}s") from exc

    if check and proc.returncode != 0:
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise FFmpegError(f"FFmpeg failed ({proc.returncode}): {err}")
    return proc


def extract_audio(
    video: str | Path,
    out_wav: str | Path,
    *,
    sr: int = 16000,
    mono: bool = True,
    timeout: float = 300.0,
) -> Path:
    """Extract PCM WAV audio from ``video`` at target sample rate and channel count."""
    src = Path(video)
    dst = Path(out_wav)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    channels = "1" if mono else "2"
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-ac",
            channels,
            str(dst),
        ],
        timeout=timeout,
    )
    log.info("Extracted audio (%d Hz, ch=%s) -> %s", sr, channels, dst)
    return dst


def make_proxy(
    video: str | Path,
    out_path: str | Path,
    *,
    height: int = 480,
    fps: int | None = None,
    crf: int = 26,
    timeout: float = 600.0,
) -> Path:
    """Create a fast low-resolution CFR H.264 proxy for downstream CV/shot analysis."""
    src = Path(video)
    dst = Path(out_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    # -2 keeps width divisible by 2 as required by yuv420p/libx264.
    vf_parts = [f"scale=-2:{height}"]
    if fps is not None:
        vf_parts.append(f"fps={fps}")

    run_ffmpeg(
        [
            "-i",
            str(src),
            "-vf",
            ",".join(vf_parts),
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
            "96k",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        timeout=timeout,
    )
    log.info("Created %dp proxy -> %s", height, dst)
    return dst


def cut(
    video: str | Path,
    out_path: str | Path,
    start: float,
    end: float,
    *,
    accurate: bool = True,
    crf: int = 21,
    timeout: float = 300.0,
) -> Path:
    """Cut ``[start, end]`` seconds from ``video``.

    When ``accurate=True``, seeks after decoding (frame-accurate, re-encodes).
    When ``accurate=False``, uses input seeking + stream copy (fast, snaps to keyframes).
    """
    src = Path(video)
    dst = Path(out_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    if start < 0 or end <= start:
        raise ValueError(f"Invalid cut interval [{start}, {end}]")
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start

    if accurate:
        args = [
            "-i",
            str(src),
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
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
            "-movflags",
            "+faststart",
            str(dst),
        ]
    else:
        args = [
            "-ss",
            f"{start:.3f}",
            "-i",
            str(src),
            "-t",
            f"{duration:.3f}",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(dst),
        ]
    run_ffmpeg(args, timeout=timeout)
    return dst


def concat(
    inputs: Sequence[str | Path],
    out_path: str | Path,
    *,
    reencode: bool = False,
    crf: int = 22,
    timeout: float = 600.0,
) -> Path:
    """Concatenate multiple media files in order using FFmpeg's concat demuxer."""
    paths = [Path(p) for p in inputs]
    if not paths:
        raise ValueError("concat requires at least one input file")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Concat input not found: {p}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        for p in paths:
            escaped = p.resolve().as_posix().replace("'", "'\\''")
            tmp.write(f"file '{escaped}'\n")
        list_path = Path(tmp.name)

    try:
        args = ["-f", "concat", "-safe", "0", "-i", str(list_path)]
        if reencode:
            args.extend(
                [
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
                    "-movflags",
                    "+faststart",
                ]
            )
        else:
            args.extend(["-c", "copy"])
        args.append(str(dst))
        run_ffmpeg(args, timeout=timeout)
    finally:
        list_path.unlink(missing_ok=True)

    return dst


def mux(
    video: str | Path,
    audio: str | Path,
    out_path: str | Path,
    *,
    subtitles: str | Path | None = None,
    audio_lang: str | None = None,
    sub_lang: str | None = None,
    keep_original_audio: bool = False,
    timeout: float = 600.0,
) -> Path:
    """Mux video with a replacement or additional audio track and optional soft subtitles."""
    v_path = Path(video)
    a_path = Path(audio)
    dst = Path(out_path)
    if not v_path.exists():
        raise FileNotFoundError(f"Video not found: {v_path}")
    if not a_path.exists():
        raise FileNotFoundError(f"Audio not found: {a_path}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    args: list[str] = ["-i", str(v_path), "-i", str(a_path)]
    s_path = Path(subtitles) if subtitles is not None else None
    if s_path is not None:
        if not s_path.exists():
            raise FileNotFoundError(f"Subtitles file not found: {s_path}")
        args.extend(["-i", str(s_path)])

    args.extend(["-map", "0:v:0"])
    if keep_original_audio:
        args.extend(["-map", "0:a?", "-map", "1:a:0"])
        new_audio_idx = 1
    else:
        args.extend(["-map", "1:a:0"])
        new_audio_idx = 0

    if s_path is not None:
        args.extend(["-map", "2:0"])

    args.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "160k"])
    if audio_lang:
        args.extend([f"-metadata:s:a:{new_audio_idx}", f"language={audio_lang}"])
    if s_path is not None:
        args.extend(["-c:s", "mov_text"])
        if sub_lang:
            args.extend(["-metadata:s:s:0", f"language={sub_lang}"])

    args.extend(["-shortest", "-movflags", "+faststart", str(dst)])
    run_ffmpeg(args, timeout=timeout)
    return dst


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's libass ``subtitles=`` filter argument."""
    posix = path.resolve().as_posix()
    # Escape colons (Windows drive letters) and single quotes for FFmpeg filtergraph syntax.
    return posix.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def burn_subtitles(
    video: str | Path,
    srt: str | Path,
    out_path: str | Path,
    *,
    style: str | None = None,
    crf: int = 21,
    timeout: float = 600.0,
) -> Path:
    """Hard-burn SRT/ASS subtitles onto video frames."""
    v_path = Path(video)
    s_path = Path(srt)
    dst = Path(out_path)
    if not v_path.exists():
        raise FileNotFoundError(f"Video not found: {v_path}")
    if not s_path.exists():
        raise FileNotFoundError(f"Subtitle file not found: {s_path}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    escaped = _escape_ffmpeg_filter_path(s_path)
    vf = f"subtitles='{escaped}'"
    if style:
        vf += f":force_style='{style}'"

    run_ffmpeg(
        [
            "-i",
            str(v_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        timeout=timeout,
    )
    return dst
