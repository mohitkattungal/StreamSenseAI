"""Audio event and scene-type segmentation (speech, music, silence, applause/crowd).

Why this design:
    * Highlight detection and ad-break suggestion need coarse audio labels across time
      (e.g. applause/crowd bursts, quiet pauses, music beds, dialogue).
    * Default ``dsp`` backend runs deterministically on CPU using interpretable acoustic
      features (RMS dBFS, spectral flatness, ZCR variance, onset-envelope peakiness).
    * Optional ``ast`` backend wraps HuggingFace's pretrained Audio Spectrogram
      Transformer (``MIT/ast-finetuned-audioset-10-10-0.4593``) with automatic fallback
      to ``dsp`` if ``transformers`` is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import librosa
import numpy as np

from streamsense.audio.extract import load_audio
from streamsense.schemas import AudioEventSegment, AudioSegmentClass

log = logging.getLogger(__name__)

ClassifyBackend = Literal["dsp", "ast"]


def _classify_window_dsp(
    win: np.ndarray,
    sr: int,
    *,
    silence_db: float = -45.0,
) -> tuple[AudioSegmentClass, float, float]:
    """Classify one audio window into {silence, speech, music, applause_crowd}."""
    rms = float(np.sqrt(np.mean(win**2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
    if rms_db < silence_db:
        conf = min(1.0, max(0.5, (silence_db - rms_db) / 20.0 + 0.5))
        return AudioSegmentClass.SILENCE, round(conf, 3), round(rms_db, 2)

    flatness = librosa.feature.spectral_flatness(y=win)[0]
    mean_flatness = float(np.mean(flatness))

    zcr = librosa.feature.zero_crossing_rate(y=win, frame_length=512, hop_length=160)[0]
    zcr_std = float(np.std(zcr))

    frame_rms = librosa.feature.rms(y=win, frame_length=512, hop_length=160)[0]
    rms_cv = float(np.std(frame_rms) / max(float(np.mean(frame_rms)), 1e-6))

    # Applause / crowd noise: broadband (high flatness) + steady/dense energy envelope
    if mean_flatness >= 0.14 and rms_cv < 0.55:
        conf = min(0.95, 0.55 + mean_flatness)
        return AudioSegmentClass.APPLAUSE_CROWD, round(conf, 3), round(rms_db, 2)

    # Speech: strong syllabic energy modulation (high RMS CV) or ZCR transitions, moderate flatness
    if rms_cv >= 0.40 or (zcr_std >= 0.045 and mean_flatness >= 0.015):
        conf = min(0.95, 0.55 + 0.4 * min(1.0, rms_cv))
        return AudioSegmentClass.SPEECH, round(conf, 3), round(rms_db, 2)

    # Otherwise tonal / sustained harmonic content -> music
    conf = min(0.95, 0.65 + max(0.0, 0.1 - mean_flatness))
    return AudioSegmentClass.MUSIC, round(conf, 3), round(rms_db, 2)


def _merge_adjacent_segments(segments: list[AudioEventSegment]) -> list[AudioEventSegment]:
    """Merge consecutive windows sharing the same :class:`AudioSegmentClass`."""
    if not segments:
        return []
    merged: list[AudioEventSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.label == prev.label and abs(seg.start_s - prev.end_s) <= 0.05:
            total_dur = max(1e-6, (prev.end_s - prev.start_s) + (seg.end_s - seg.start_s))
            w_prev = prev.end_s - prev.start_s
            w_curr = seg.end_s - seg.start_s
            avg_conf = (prev.confidence * w_prev + seg.confidence * w_curr) / total_dur
            avg_rms = (prev.rms_db * w_prev + seg.rms_db * w_curr) / total_dur
            merged[-1] = AudioEventSegment(
                start_s=prev.start_s,
                end_s=seg.end_s,
                label=prev.label,
                confidence=round(avg_conf, 3),
                rms_db=round(avg_rms, 2),
            )
        else:
            merged.append(seg)
    return merged


def _classify_with_ast(audio: np.ndarray, sr: int, window_s: float) -> list[AudioEventSegment]:
    """Optional HuggingFace AST classifier mapped to stream event classes."""
    from transformers import pipeline

    clf = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")
    win_len = max(1, int(window_s * sr))
    raw_segments: list[AudioEventSegment] = []

    for start_idx in range(0, len(audio), win_len):
        win = audio[start_idx : start_idx + win_len]
        if len(win) < int(0.25 * sr):
            continue
        start_s = round(start_idx / sr, 3)
        end_s = round((start_idx + len(win)) / sr, 3)
        rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(win**2) + 1e-12)), 1e-9)))
        if rms_db < -45.0:
            raw_segments.append(
                AudioEventSegment(
                    start_s=start_s,
                    end_s=end_s,
                    label=AudioSegmentClass.SILENCE,
                    confidence=0.9,
                    rms_db=round(rms_db, 2),
                )
            )
            continue
        preds = clf({"raw": win, "sampling_rate": sr}, top_k=3)
        top_label = str(preds[0]["label"]).lower()
        score = float(preds[0]["score"])
        if any(k in top_label for k in ("applause", "crowd", "cheer", "clapping")):
            mapped = AudioSegmentClass.APPLAUSE_CROWD
        elif any(k in top_label for k in ("speech", "narration", "conversation", "talk")):
            mapped = AudioSegmentClass.SPEECH
        else:
            mapped = AudioSegmentClass.MUSIC
        raw_segments.append(
            AudioEventSegment(
                start_s=start_s,
                end_s=end_s,
                label=mapped,
                confidence=round(min(1.0, score), 3),
                rms_db=round(rms_db, 2),
            )
        )
    return _merge_adjacent_segments(raw_segments)


def classify_audio_events(
    audio_path: str | Path,
    *,
    backend: ClassifyBackend = "dsp",
    window_s: float = 1.0,
    silence_db: float = -45.0,
    sr: int = 16000,
    merge_adjacent: bool = True,
) -> list[AudioEventSegment]:
    """Segment ``audio_path`` into ``speech``, ``music``, ``silence``, or ``applause_crowd``."""
    audio, actual_sr = load_audio(audio_path, sr=sr, mono=True)
    if audio.size == 0:
        return []

    if backend == "ast":
        try:
            return _classify_with_ast(audio, actual_sr, window_s)
        except Exception as exc:
            log.warning("AST classifier unavailable (%s); falling back to DSP classifier", exc)

    win_len = max(1, int(window_s * actual_sr))
    segments: list[AudioEventSegment] = []
    for start_idx in range(0, len(audio), win_len):
        win = audio[start_idx : start_idx + win_len]
        if len(win) < int(0.2 * actual_sr):
            continue
        label, conf, rms_db = _classify_window_dsp(win, actual_sr, silence_db=silence_db)
        segments.append(
            AudioEventSegment(
                start_s=round(start_idx / actual_sr, 3),
                end_s=round((start_idx + len(win)) / actual_sr, 3),
                label=label,
                confidence=conf,
                rms_db=rms_db,
            )
        )

    out = _merge_adjacent_segments(segments) if merge_adjacent else segments
    log.info(
        "Classified %d audio event segment(s) in %s (backend=%s)", len(out), audio_path, backend
    )
    return out
