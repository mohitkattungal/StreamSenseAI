"""Integration tests for FFmpeg subprocess operations using synthetic media."""

from __future__ import annotations

from pathlib import Path

import pytest

from streamsense.io.ffmpeg_ops import (
    FFmpegError,
    burn_subtitles,
    concat,
    cut,
    extract_audio,
    make_proxy,
    mux,
    run_ffmpeg,
)
from streamsense.io.ffprobe import probe_media
from streamsense.io.subtitles import write_subtitles
from streamsense.schemas import SubtitleCue

pytestmark = pytest.mark.needs_ffmpeg


def test_extract_audio_and_make_proxy(synthetic_video: Path, tmp_path: Path) -> None:
    wav = extract_audio(synthetic_video, tmp_path / "audio.wav", sr=16000, mono=True)
    a_info = probe_media(wav)
    assert a_info.sample_rate == 16000
    assert a_info.channels == 1

    proxy = make_proxy(synthetic_video, tmp_path / "proxy.mp4", height=180, fps=25)
    v_info = probe_media(proxy)
    assert v_info.height == 180
    assert v_info.width is not None and v_info.width % 2 == 0


def test_cut_accurate_and_concat(synthetic_video: Path, tmp_path: Path) -> None:
    c1 = cut(synthetic_video, tmp_path / "c1.mp4", 0.0, 2.0, accurate=True)
    c2 = cut(synthetic_video, tmp_path / "c2.mp4", 3.5, 5.5, accurate=True)
    assert probe_media(c1).duration_s == pytest.approx(2.0, abs=0.25)
    assert probe_media(c2).duration_s == pytest.approx(2.0, abs=0.25)

    joined = concat([c1, c2], tmp_path / "joined.mp4")
    assert probe_media(joined).duration_s == pytest.approx(4.0, abs=0.4)


def test_mux_and_burn_subtitles(
    synthetic_video: Path,
    synthetic_audio: Path,
    tmp_path: Path,
) -> None:
    srt = write_subtitles(
        [SubtitleCue(index=1, start_s=0.5, end_s=3.5, text="StreamSense AI demo")],
        tmp_path / "subs.srt",
    )
    muxed = mux(
        synthetic_video,
        synthetic_audio,
        tmp_path / "muxed.mp4",
        subtitles=srt,
        audio_lang="hin",
        keep_original_audio=True,
    )
    m_info = probe_media(muxed)
    assert m_info.num_streams >= 3

    burned = burn_subtitles(synthetic_video, srt, tmp_path / "burned.mp4")
    b_info = probe_media(burned)
    assert b_info.video_codec == "h264"


def test_run_ffmpeg_invalid_flag_raises() -> None:
    with pytest.raises(FFmpegError):
        run_ffmpeg(["-invalid_nonexistent_flag_xyz"])
