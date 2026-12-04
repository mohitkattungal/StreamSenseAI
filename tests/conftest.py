"""Shared fixtures. Media is synthesised with FFmpeg lavfi so CI needs no downloads."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

CUT_TIME_S = 3.0  # known hard cut in the synthetic video


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


@pytest.fixture(autouse=True)
def _disable_live_api_keys_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent pytest from hitting external Gemini/Groq APIs using local .env keys."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")


@pytest.fixture(scope="session")
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory, ffmpeg_available: bool) -> Path:
    """6 s 320x240@25 fps clip: testsrc (0-3 s) hard-cut to smptebars (3-6 s) + 440 Hz tone."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg/ffprobe not installed")
    out = tmp_path_factory.mktemp("media") / "synthetic.mp4"
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=d={CUT_TIME_S}:s=320x240:r=25",
            "-f", "lavfi", "-i", f"smptebars=d={CUT_TIME_S}:s=320x240:r=25",
            "-f", "lavfi", "-i", f"sine=f=440:d={2 * CUT_TIME_S}:r=16000",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out),
        ]
    )  # fmt: skip
    return out


@pytest.fixture(scope="session")
def synthetic_audio(tmp_path_factory: pytest.TempPathFactory, ffmpeg_available: bool) -> Path:
    """5 s mono 16 kHz sine-sweep WAV."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "synthetic.wav"
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "sine=f=300:d=5:r=16000",
            "-ac", "1", str(out),
        ]
    )  # fmt: skip
    return out
