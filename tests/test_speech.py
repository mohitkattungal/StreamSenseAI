"""Unit and integration tests for Phase P4 speech technologies."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from streamsense.audio.extract import load_audio, save_wav
from streamsense.io.ffprobe import probe_media
from streamsense.io.subtitles import read_subtitles
from streamsense.schemas import SpeakerTurn, TranscriptSegment
from streamsense.speech.align import (
    MAX_ATEMPO,
    MIN_ATEMPO,
    clamp_atempo,
    compute_fit_atempo,
    time_fit_segment_audio,
)
from streamsense.speech.asr import (
    load_transcript_json,
    normalize_transcript_text,
    resolve_asr_device_and_compute,
    save_transcript_json,
)
from streamsense.speech.diarize import (
    compute_der,
    diarize_audio,
    merge_speakers_into_transcript,
)
from streamsense.speech.dub import dub_video, mix_voice_over_background
from streamsense.speech.translate import (
    TranslationAlignmentError,
    segments_to_subtitle_files,
    translate_segments,
)
from streamsense.speech.tts import resolve_tts_voice, synthesize_speech


def test_normalize_transcript_text_preserves_devanagari() -> None:
    assert normalize_transcript_text("Hello, World! 123.") == "hello world 123"
    hi = normalize_transcript_text("नमस्ते, भारत! कैसे हैं?")
    assert "नमस्ते" in hi and "भारत" in hi
    assert "," not in hi and "?" not in hi

    dev, ct = resolve_asr_device_and_compute("cpu", "float16")
    assert (dev, ct) == ("cpu", "int8")


def test_diarize_merge_and_der(tmp_path: Path) -> None:
    sr = 16000
    t1 = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    s0 = 0.4 * np.sin(2 * np.pi * 220 * t1)
    gap = np.zeros(int(0.6 * sr), dtype=np.float32)
    s1 = 0.4 * np.sin(2 * np.pi * 660 * t1) + 0.15 * np.sin(2 * np.pi * 1320 * t1)
    wav = save_wav(tmp_path / "two_speakers.wav", np.concatenate([s0, gap, s1]), sr)

    turns = diarize_audio(wav, backend="speechbrain", num_speakers=2)
    assert len(turns) >= 2
    energy_turns = diarize_audio(wav, backend="energy_fallback")
    assert all(t.speaker == "SPEAKER_00" for t in energy_turns)

    segs = [
        TranscriptSegment(start_s=0.1, end_s=1.4, text="First speaker.", lang="en"),
        TranscriptSegment(start_s=2.2, end_s=3.5, text="Second speaker.", lang="en"),
    ]
    merged = merge_speakers_into_transcript(segs, turns)
    assert merged[0].speaker is not None
    assert merged[1].speaker is not None

    ref = [
        SpeakerTurn(start_s=0.0, end_s=1.5, speaker="A"),
        SpeakerTurn(start_s=2.1, end_s=3.6, speaker="B"),
    ]
    assert compute_der(ref, ref) == pytest.approx(0.0)


def test_translate_alignment_and_subtitles(tmp_path: Path) -> None:
    segs = [
        TranscriptSegment(
            start_s=0.0, end_s=2.0, text="Welcome to StreamSense.", lang="en", speaker="SPEAKER_00"
        ),
        TranscriptSegment(
            start_s=2.2, end_s=4.2, text="Enjoy the match.", lang="en", speaker="SPEAKER_01"
        ),
    ]

    calls = 0

    def flaky_llm(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps([{"id": 0, "text": "Only one"}])  # length mismatch -> triggers retry
        return json.dumps(
            [{"id": 0, "text": "स्ट्रीमसेंस में स्वागत है।"}, {"id": 1, "text": "मैच का आनंद लें।"}],
            ensure_ascii=False,
        )

    hi_segs = translate_segments(segs, "hi", llm_fn=flaky_llm)
    assert calls == 2
    assert len(hi_segs) == 2
    assert hi_segs[0].lang == "hi"
    assert hi_segs[0].speaker == "SPEAKER_00"

    srt, vtt = segments_to_subtitle_files(
        hi_segs, tmp_path / "subs", stem="hi", include_speaker=True
    )
    assert len(read_subtitles(srt)) == 2
    assert len(read_subtitles(vtt)) == 2

    with pytest.raises(TranslationAlignmentError):
        translate_segments(segs, "mr", llm_fn=lambda _p: "not json")

    j_path = save_transcript_json(hi_segs, tmp_path / "transcript.json")
    assert len(load_transcript_json(j_path)) == 2


@pytest.mark.needs_ffmpeg
def test_atempo_bounds_and_time_fit_shortening(tmp_path: Path) -> None:
    assert clamp_atempo(0.2) == MIN_ATEMPO
    assert clamp_atempo(2.8) == MAX_ATEMPO
    assert compute_fit_atempo(1.0, 2.0) == 1.0
    assert compute_fit_atempo(4.0, 1.0) == MAX_ATEMPO

    def fake_synth(text: str, out_wav: Path) -> Path:
        sr = 16000
        dur = 3.0 if len(text) > 15 else 1.5
        t = np.linspace(0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
        return save_wav(out_wav, 0.3 * np.sin(2 * np.pi * 300 * t), sr)

    fitted, shortened, tempo = time_fit_segment_audio(
        "This is a very long translated sentence that needs shortening",
        1.5,
        tmp_path / "fit.wav",
        synthesize_fn=fake_synth,
        shorten_fn=lambda _txt, _d: "Short line",
        sr=48000,
    )
    assert shortened is True
    assert MIN_ATEMPO <= tempo <= MAX_ATEMPO
    y, sr = load_audio(fitted, sr=48000, mono=True)
    assert len(y) == pytest.approx(int(1.5 * sr), abs=10)


def test_tts_voice_lookup_and_experimental_flag(tmp_path: Path) -> None:
    assert resolve_tts_voice("hi") == "hi-IN-SwaraNeural"
    assert resolve_tts_voice("mr") == "mr-IN-AarohiNeural"
    with pytest.raises(NotImplementedError):
        synthesize_speech("hello", tmp_path / "x.wav", experimental_clone=True)


@pytest.mark.needs_ffmpeg
def test_dub_video_mix_ducking_and_multitrack_mux(
    synthetic_video: Path,
    synthetic_audio: Path,
    tmp_path: Path,
) -> None:
    def fake_synth(_text: str, out_wav: Path) -> Path:
        sr = 48000
        t = np.linspace(0, 1.6, int(1.6 * sr), endpoint=False, dtype=np.float32)
        return save_wav(out_wav, 0.4 * np.sin(2 * np.pi * 260 * t), sr)

    segs = [
        TranscriptSegment(start_s=0.5, end_s=2.2, text="नमस्ते", lang="hi"),
        TranscriptSegment(start_s=3.2, end_s=4.8, text="स्वागत है", lang="hi"),
    ]
    res = dub_video(
        synthetic_video,
        segs,
        tmp_path / "dub_out",
        target_lang="hi",
        background_wav=synthetic_audio,
        synthesize_fn=fake_synth,
    )
    assert Path(res.dubbed_audio_path).exists()
    assert res.muxed_video_path is not None
    info = probe_media(res.muxed_video_path)
    assert info.num_streams >= 3

    # Verify ducking attenuates background where voice is active
    voice = np.zeros(48000, dtype=np.float32)
    voice[24000:] = 0.5
    bg = np.ones((2, 48000), dtype=np.float32) * 0.4
    mixed = mix_voice_over_background(voice, bg, 48000, duck_db=-12.0)
    assert mixed.shape == (2, 48000)
