"""Media I/O utilities: probing, FFmpeg subprocess operations, and SRT/WebVTT subtitles."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.io.ffmpeg_ops import (
        FFmpegError,
        FFmpegTimeoutError,
        burn_subtitles,
        concat,
        cut,
        extract_audio,
        make_proxy,
        mux,
        run_ffmpeg,
    )
    from streamsense.io.ffprobe import ProbeError, format_media_table, probe_media
    from streamsense.io.subtitles import (
        enforce_ott_rules,
        parse_srt,
        parse_vtt,
        read_subtitles,
        to_srt,
        to_vtt,
        wrap_lines,
        write_subtitles,
    )

_EXPORTS: dict[str, str] = {
    "FFmpegError": "streamsense.io.ffmpeg_ops",
    "FFmpegTimeoutError": "streamsense.io.ffmpeg_ops",
    "burn_subtitles": "streamsense.io.ffmpeg_ops",
    "concat": "streamsense.io.ffmpeg_ops",
    "cut": "streamsense.io.ffmpeg_ops",
    "extract_audio": "streamsense.io.ffmpeg_ops",
    "make_proxy": "streamsense.io.ffmpeg_ops",
    "mux": "streamsense.io.ffmpeg_ops",
    "run_ffmpeg": "streamsense.io.ffmpeg_ops",
    "ProbeError": "streamsense.io.ffprobe",
    "format_media_table": "streamsense.io.ffprobe",
    "probe_media": "streamsense.io.ffprobe",
    "enforce_ott_rules": "streamsense.io.subtitles",
    "parse_srt": "streamsense.io.subtitles",
    "parse_vtt": "streamsense.io.subtitles",
    "read_subtitles": "streamsense.io.subtitles",
    "to_srt": "streamsense.io.subtitles",
    "to_vtt": "streamsense.io.subtitles",
    "wrap_lines": "streamsense.io.subtitles",
    "write_subtitles": "streamsense.io.subtitles",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "FFmpegError",
    "FFmpegTimeoutError",
    "ProbeError",
    "burn_subtitles",
    "concat",
    "cut",
    "enforce_ott_rules",
    "extract_audio",
    "format_media_table",
    "make_proxy",
    "mux",
    "parse_srt",
    "parse_vtt",
    "probe_media",
    "read_subtitles",
    "run_ffmpeg",
    "to_srt",
    "to_vtt",
    "wrap_lines",
    "write_subtitles",
]
