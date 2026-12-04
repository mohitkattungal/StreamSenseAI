"""Tests for clipping, EBU R128 loudness normalisation, and ABR/HLS transcoding."""

from __future__ import annotations

from pathlib import Path

import pytest

from streamsense.audio.loudness import normalize_loudness, parse_loudnorm_json
from streamsense.io.ffprobe import probe_media
from streamsense.schemas import Shot
from streamsense.video.clipping import extract_shot_clips
from streamsense.video.transcode import RenditionSpec, transcode_abr_ladder

pytestmark = pytest.mark.needs_ffmpeg


def test_parse_loudnorm_json_extracts_fields() -> None:
    stderr = (
        'frame= 100\n{\n\t"input_i" : "-18.50",\n\t"input_tp" : "-1.20",\n'
        '\t"input_lra" : "4.10",\n\t"input_thresh" : "-29.00",\n'
        '\t"target_offset" : "-4.50"\n}\n'
    )
    parsed = parse_loudnorm_json(stderr)
    assert parsed["input_i"] == "-18.50"
    assert parsed["target_offset"] == "-4.50"


def test_normalize_loudness_two_pass(synthetic_video: Path, tmp_path: Path) -> None:
    out_mp4 = tmp_path / "norm.mp4"
    stats = normalize_loudness(synthetic_video, out_mp4, target_i=-23.0)
    assert out_mp4.exists()
    assert stats.two_pass_applied is True
    assert stats.output_i is not None
    assert stats.output_i == pytest.approx(-23.0, abs=1.5)


def test_extract_shot_clips_accurate_and_fast(synthetic_video: Path, tmp_path: Path) -> None:
    shots = [
        Shot(shot_id=0, start_s=0.0, end_s=2.5, start_frame=0, end_frame=62),
        Shot(shot_id=1, start_s=3.0, end_s=5.5, start_frame=75, end_frame=137),
    ]
    accurate_clips = extract_shot_clips(synthetic_video, shots, tmp_path / "acc", accurate=True)
    fast_clips = extract_shot_clips(synthetic_video, shots, tmp_path / "fast", accurate=False)
    assert len(accurate_clips) == 2
    assert len(fast_clips) == 2
    assert probe_media(accurate_clips[0]).duration_s == pytest.approx(2.5, abs=0.25)


def test_transcode_abr_ladder_and_hls(synthetic_video: Path, tmp_path: Path) -> None:
    ladder = (
        RenditionSpec(label="720p", height=720, crf=21, audio_bitrate="128k"),
        RenditionSpec(label="480p", height=480, crf=23, audio_bitrate="96k"),
    )
    result, stats = transcode_abr_ladder(
        synthetic_video,
        tmp_path / "abr",
        ladder=ladder,
        hls_label="480p",
        hls_segment_time_s=2,
        apply_loudnorm=True,
    )
    assert stats is not None
    assert len(result.renditions) == 2
    assert [r.height for r in result.renditions] == [720, 480]
    for r in result.renditions:
        assert Path(r.path).exists()
        assert r.size_bytes > 0

    assert result.hls_playlist_path is not None
    playlist = Path(result.hls_playlist_path)
    assert playlist.exists()
    text = playlist.read_text(encoding="utf-8")
    assert "#EXTM3U" in text
    assert ".ts" in text
