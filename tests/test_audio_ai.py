"""Unit and integration tests for Phase P3 audio AI modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eval.eval_fingerprint import _add_noise_snr, _ffmpeg_transform_wav, _synthesize_track
from eval.eval_separation import _make_applause, _make_music_bed, _make_speech_like, _mix_at_snr

from streamsense.audio.classify import classify_audio_events
from streamsense.audio.enhance import (
    compute_si_sdr,
    enhance_audio,
    normalize_lufs_array,
    reduce_noise_array,
)
from streamsense.audio.extract import (
    load_audio,
    peak_normalize,
    prepare_audio_tracks,
    resample_audio,
    save_wav,
)
from streamsense.audio.fingerprint import FingerprintIndex, pack_hash
from streamsense.audio.separate import _overlap_add_chunks, separate_stems
from streamsense.schemas import AudioSegmentClass


def test_peak_normalize_and_resample(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2 * np.pi * 440 * t)
    normed = peak_normalize(sig, target_peak=0.9)
    assert float(np.max(np.abs(normed))) == pytest.approx(0.9, abs=1e-4)

    res = resample_audio(normed, 16000, 8000)
    assert len(res) == 8000

    wav = save_wav(tmp_path / "tone.wav", normed, sr)
    loaded, out_sr = load_audio(wav, sr=8000, mono=True)
    assert out_sr == 8000
    assert len(loaded) == 8000


@pytest.mark.needs_ffmpeg
def test_prepare_audio_tracks_from_video(synthetic_video: Path, tmp_path: Path) -> None:
    a16, b48 = prepare_audio_tracks(synthetic_video, tmp_path / "audio_prep")
    y16, sr16 = load_audio(a16, sr=None, mono=False)
    y48, sr48 = load_audio(b48, sr=None, mono=False)
    assert sr16 == 16000
    assert y16.shape[0] == 1
    assert sr48 == 48000
    assert y48.shape[0] == 2


def test_separate_stems_hpss_and_overlap_add(tmp_path: Path) -> None:
    sr = 16000
    speech = _make_speech_like(2.0, sr, seed=1)
    music = _make_music_bed(2.0, sr)
    mix = _mix_at_snr(speech, music, 5.0)
    mix_wav = save_wav(tmp_path / "mix.wav", mix, sr)

    res = separate_stems(mix_wav, tmp_path / "stems", backend="hpss_fallback")
    assert Path(res.vocals_path).exists()
    assert Path(res.background_path).exists()
    assert res.model_name == "hpss_fallback"

    c1 = np.ones((2, 1000), dtype=np.float32)
    c2 = np.ones((2, 1000), dtype=np.float32) * 3.0
    stitched = _overlap_add_chunks([(0, 1000, c1), (600, 1600, c2)], 1600, 400)
    assert stitched.shape == (2, 1600)
    assert float(stitched[0, 0]) == pytest.approx(1.0)
    assert float(stitched[0, -1]) == pytest.approx(3.0)


def test_enhance_si_sdr_improvement_and_loudness(tmp_path: Path) -> None:
    sr = 16000
    clean = _make_speech_like(2.5, sr, seed=11)
    rng = np.random.default_rng(3)
    noisy = _mix_at_snr(clean, rng.normal(0, 1, len(clean)).astype(np.float32), 5.0)
    in_sdr = compute_si_sdr(noisy, clean)
    denoised = reduce_noise_array(noisy, sr, backend="noisereduce", stationary=True)
    out_sdr = compute_si_sdr(denoised, clean)
    assert out_sdr > in_sdr

    # DeepFilterNet falls back gracefully when optional package is absent
    fb = reduce_noise_array(noisy, sr, backend="deepfilternet", stationary=True)
    assert len(fb) == len(noisy)

    normed = normalize_lufs_array(clean, sr, target_lufs=-23.0)
    assert len(normed) == len(clean)

    in_wav = save_wav(tmp_path / "noisy.wav", noisy, sr)
    out_wav = enhance_audio(in_wav, tmp_path / "clean.wav", stationary=True)
    assert out_wav.exists()


@pytest.mark.needs_ffmpeg
def test_fingerprint_crop_noise_mp3_and_sqlite(tmp_path: Path) -> None:
    assert pack_hash(10, 20, 5) == ((10 << 20) | (20 << 10) | 5)
    db_path = tmp_path / "fp.db"
    idx = FingerprintIndex(db_path=db_path)
    try:
        tracks = {f"t{i}": _synthesize_track(i, duration_s=18.0, sr=16000) for i in range(6)}
        for tid, wav in tracks.items():
            assert idx.index_array(tid, wav, sr=16000) > 20
        assert idx.num_tracks == 6

        target_id = "t3"
        crop = tracks[target_id][32000 : 32000 + 16000 * 10]
        assert idx.identify_array(crop, sr=16000, top_k=1)[0].track_id == target_id

        noisy_q = _add_noise_snr(crop, 10.0, np.random.default_rng(77))
        assert idx.identify_array(noisy_q, sr=16000, top_k=1)[0].track_id == target_id

        mp3_q = _ffmpeg_transform_wav(crop, 16000, tmp_path, "mp3_64kbps")
        assert idx.identify_array(mp3_q, sr=16000, top_k=1)[0].track_id == target_id
    finally:
        idx.close()


def test_audio_event_classifier_distinguishes_classes(tmp_path: Path) -> None:
    sr = 16000
    speech = _make_speech_like(2.0, sr, seed=5)
    music = _make_music_bed(2.0, sr)
    silence = np.zeros(2 * sr, dtype=np.float32)
    applause = _make_applause(2.0, sr, seed=8)
    combined = np.concatenate([silence, speech, music, applause])
    wav = save_wav(tmp_path / "events.wav", combined, sr)

    segs = classify_audio_events(wav, backend="dsp", window_s=1.0, merge_adjacent=True)
    labels = [s.label for s in segs]
    assert AudioSegmentClass.SILENCE in labels
    assert AudioSegmentClass.SPEECH in labels
    assert AudioSegmentClass.APPLAUSE_CROWD in labels
