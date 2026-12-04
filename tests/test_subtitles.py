"""Unit tests for SRT/WebVTT serialization, parsing, and OTT formatting rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from streamsense.io.subtitles import (
    enforce_ott_rules,
    format_timestamp,
    parse_srt,
    parse_timestamp,
    parse_vtt,
    read_subtitles,
    to_srt,
    to_vtt,
    wrap_lines,
    write_subtitles,
)
from streamsense.schemas import SubtitleCue


def test_timestamp_round_trip() -> None:
    for sec in (0.0, 1.234, 65.5, 3661.089):
        srt_ts = format_timestamp(sec, vtt=False)
        vtt_ts = format_timestamp(sec, vtt=True)
        assert "," in srt_ts
        assert "." in vtt_ts
        assert parse_timestamp(srt_ts) == pytest.approx(sec, abs=1e-3)
        assert parse_timestamp(vtt_ts) == pytest.approx(sec, abs=1e-3)


def test_wrap_lines_respects_max_chars() -> None:
    text = "This is a realistic OTT dialogue line that definitely exceeds forty two characters."
    lines = wrap_lines(text, max_chars_per_line=42)
    assert all(len(line) <= 42 for line in lines)
    assert " ".join(lines) == text


def test_enforce_ott_rules_splits_long_cues_and_clamps_bounds() -> None:
    long_text = (
        "Welcome back everyone to tonight's live championship match where both teams "
        "have fought tirelessly across every single inning to reach this final over."
    )
    cues = [SubtitleCue(index=1, start_s=0.0, end_s=10.0, text=long_text)]
    formatted = enforce_ott_rules(cues)

    assert len(formatted) >= 2
    for idx, cue in enumerate(formatted):
        lines = cue.text.splitlines()
        assert len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)
        assert cue.duration_s <= 7.0 + 1e-6
        if idx + 1 < len(formatted):
            assert cue.end_s <= formatted[idx + 1].start_s + 1e-6


def test_enforce_ott_rules_respects_min_duration_for_short_cue() -> None:
    cues = [SubtitleCue(index=1, start_s=2.0, end_s=2.2, text="Hello!")]
    formatted = enforce_ott_rules(cues)
    assert len(formatted) == 1
    assert formatted[0].duration_s >= 1.0 - 1e-6


def test_srt_and_vtt_round_trip(tmp_path: Path) -> None:
    cues = [
        SubtitleCue(index=1, start_s=0.5, end_s=2.5, text="First line here"),
        SubtitleCue(index=2, start_s=3.0, end_s=5.0, text="Second line\nwith break"),
    ]
    srt_text = to_srt(cues)
    vtt_text = to_vtt(cues)
    assert vtt_text.startswith("WEBVTT")
    assert len(parse_srt(srt_text)) == 2
    assert len(parse_vtt(vtt_text)) == 2

    srt_path = write_subtitles(cues, tmp_path / "out.srt", apply_ott_rules=False)
    vtt_path = write_subtitles(cues, tmp_path / "out.vtt", apply_ott_rules=False)
    assert [c.text for c in read_subtitles(srt_path)] == [c.text for c in cues]
    assert [c.start_s for c in read_subtitles(vtt_path)] == [0.5, 3.0]
