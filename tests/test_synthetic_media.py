"""Sanity checks that the on-the-fly FFmpeg fixtures are valid (guards every later phase)."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.conftest import CUT_TIME_S

pytestmark = pytest.mark.needs_ffmpeg


def _probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return json.loads(out.stdout)


def test_synthetic_video_streams(synthetic_video: Path) -> None:
    info = _probe(synthetic_video)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert kinds == {"video", "audio"}
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (320, 240)
    assert float(info["format"]["duration"]) == pytest.approx(2 * CUT_TIME_S, abs=0.3)


def test_synthetic_audio_is_mono_16k(synthetic_audio: Path) -> None:
    stream = _probe(synthetic_audio)["streams"][0]
    assert stream["channels"] == 1
    assert int(stream["sample_rate"]) == 16000
