"""ABR-ladder transcoding and HLS packaging with optional EBU R128 loudness normalisation.

Why this design:
    * OTT streaming services serve an Adaptive Bitrate (ABR) ladder (e.g. 1080p, 720p,
      480p) so players switch cleanly on bandwidth drops without rebuffering.
    * Encoding with ``libx264``, ``-preset veryfast``, ``-crf 20..23``, and
      ``-movflags +faststart`` places the MP4 ``moov`` atom at the front for instant
      progressive playback, while ``scale=-2:<H>`` enforces even widths required by YUV420p.
    * Packaging one rendition as VOD HLS (``.m3u8`` + 6 s ``.ts`` segments) demonstrates
      standard chunked OTT delivery.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from streamsense.audio.loudness import normalize_loudness
from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import LoudnessStats, RenditionInfo, TranscodeResult

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RenditionSpec:
    """Target profile for one rung of the ABR ladder."""

    label: str
    height: int
    crf: int
    audio_bitrate: str


DEFAULT_ABR_LADDER: tuple[RenditionSpec, ...] = (
    RenditionSpec(label="1080p", height=1080, crf=20, audio_bitrate="192k"),
    RenditionSpec(label="720p", height=720, crf=21, audio_bitrate="128k"),
    RenditionSpec(label="480p", height=480, crf=23, audio_bitrate="96k"),
)


def transcode_rendition(
    src_path: str | Path,
    dst_path: str | Path,
    spec: RenditionSpec,
    *,
    preset: str = "veryfast",
    audio_sr: int = 48000,
    timeout: float = 900.0,
) -> RenditionInfo:
    """Transcode ``src_path`` into a single H.264/AAC MP4 rendition described by ``spec``."""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    args = [
        "-i",
        str(src),
        "-vf",
        f"scale=-2:{spec.height}",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(spec.crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if info.audio_codec is not None:
        args.extend(["-c:a", "aac", "-b:a", spec.audio_bitrate, "-ar", str(audio_sr)])
    else:
        args.append("-an")
    args.extend(["-movflags", "+faststart", str(dst)])

    run_ffmpeg(args, timeout=timeout)
    out_info = probe_media(dst)
    size_bytes = dst.stat().st_size
    bitrate_kbps = (
        round(out_info.bitrate_bps / 1000.0, 2)
        if out_info.bitrate_bps
        else round((size_bytes * 8.0 / max(out_info.duration_s, 1e-3)) / 1000.0, 2)
    )
    rendition = RenditionInfo(
        label=spec.label,
        path=str(dst),
        width=out_info.width or 2,
        height=out_info.height or spec.height,
        bitrate_kbps=bitrate_kbps,
        size_bytes=size_bytes,
        crf=spec.crf,
    )
    log.info(
        "Rendition %s (%dx%d): %.1f kbps, %.2f MB -> %s",
        rendition.label,
        rendition.width,
        rendition.height,
        rendition.bitrate_kbps,
        rendition.size_bytes / (1024 * 1024),
        dst.name,
    )
    return rendition


def package_hls(
    src_path: str | Path,
    hls_dir: str | Path,
    *,
    segment_time_s: int = 6,
    playlist_name: str = "playlist.m3u8",
    timeout: float = 600.0,
) -> Path:
    """Package an already-transcoded H.264/AAC MP4 into VOD HLS (``.m3u8`` + ``.ts``)."""
    src = Path(src_path)
    out_dir = Path(hls_dir)
    if not src.exists():
        raise FileNotFoundError(f"HLS source video not found: {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    playlist = out_dir / playlist_name
    seg_pattern = out_dir / "seg_%03d.ts"

    run_ffmpeg(
        [
            "-i",
            str(src),
            "-c",
            "copy",
            "-hls_time",
            str(segment_time_s),
            "-hls_playlist_type",
            "vod",
            "-hls_segment_filename",
            str(seg_pattern),
            str(playlist),
        ],
        timeout=timeout,
    )
    log.info("Packaged HLS playlist (%ds segments) -> %s", segment_time_s, playlist)
    return playlist


def transcode_abr_ladder(
    src_path: str | Path,
    out_dir: str | Path,
    *,
    ladder: tuple[RenditionSpec, ...] = DEFAULT_ABR_LADDER,
    hls_label: str = "480p",
    hls_segment_time_s: int = 6,
    apply_loudnorm: bool = True,
    target_lufs: float = -23.0,
) -> tuple[TranscodeResult, LoudnessStats | None]:
    """Transcode ``src_path`` into an ABR ladder plus an HLS playlist for ``hls_label``."""
    src = Path(src_path)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    info = probe_media(src)
    working_src = src
    loudness_stats: LoudnessStats | None = None

    if apply_loudnorm and info.audio_codec is not None:
        norm_path = dst_dir / f"{src.stem}_loudnorm.mp4"
        loudness_stats = normalize_loudness(src, norm_path, target_i=target_lufs)
        working_src = norm_path

    renditions: list[RenditionInfo] = []
    for spec in ladder:
        out_mp4 = dst_dir / f"{src.stem}_{spec.label}.mp4"
        renditions.append(transcode_rendition(working_src, out_mp4, spec))

    hls_source = next((r for r in renditions if r.label == hls_label), renditions[-1])
    hls_dir = dst_dir / f"hls_{hls_source.label}"
    playlist = package_hls(hls_source.path, hls_dir, segment_time_s=hls_segment_time_s)

    return (
        TranscodeResult(
            renditions=renditions,
            hls_playlist_path=str(playlist),
            hls_segment_dir=str(hls_dir),
        ),
        loudness_stats,
    )
