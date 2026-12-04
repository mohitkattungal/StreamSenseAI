"""Tests for ffprobe metadata extraction, VFR detection, and CLI table output."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from streamsense.io.ffprobe import (
    ProbeError,
    detect_vfr,
    format_media_table,
    parse_probe_json,
    probe_media,
)


def test_detect_vfr_flags_divergent_rates() -> None:
    assert detect_vfr(30.0, 24.0) is True
    assert detect_vfr(25.0, 25.0) is False
    assert detect_vfr(30000 / 1001, 29.97) is False
    assert detect_vfr(None, 25.0) is False


def test_parse_probe_json_vfr_and_audio_only() -> None:
    vfr_payload = {
        "format": {"format_name": "mov,mp4,m4a", "duration": "10.5", "bit_rate": "1200000"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1280,
                "height": 720,
                "r_frame_rate": "60/1",
                "avg_frame_rate": "29/1",
                "pix_fmt": "yuv420p",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
            },
        ],
    }
    info = parse_probe_json(vfr_payload, "clip.mp4")
    assert info.is_vfr is True
    assert info.width == 1280
    assert info.height == 720
    assert info.channels == 2
    assert "Resolution" in format_media_table(info)

    audio_only = {
        "format": {"format_name": "wav", "duration": "4.0"},
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "pcm_s16le",
                "sample_rate": "16000",
                "channels": 1,
            }
        ],
    }
    a_info = parse_probe_json(audio_only, "a.wav")
    assert a_info.video_codec is None
    assert a_info.is_vfr is False
    assert a_info.sample_rate == 16000


def test_probe_media_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe_media(tmp_path / "missing.mp4")


@pytest.mark.needs_ffmpeg
def test_probe_media_on_synthetic_video_and_cli(synthetic_video: Path) -> None:
    info = probe_media(synthetic_video)
    assert info.width == 320
    assert info.height == 240
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    assert info.is_vfr is False

    proc = subprocess.run(
        [sys.executable, "-m", "streamsense.io.ffprobe", str(synthetic_video)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Resolution" in proc.stdout
    assert "320x240" in proc.stdout


@pytest.mark.needs_ffmpeg
def test_probe_media_invalid_file_raises_probe_error(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real video")
    with pytest.raises(ProbeError):
        probe_media(bad)
