"""Time-fit alignment for dubbed TTS clips using bounded FFmpeg ``atempo`` [0.85, 1.25].

Why this design:
    * Translated text often speaks longer or shorter than the original speaker's slot.
    * Stretching speed outside ``[0.85x, 1.25x]`` sounds noticeably robotic or chipmunked.
      Therefore, we clamp ``atempo`` strictly inside ``[0.85, 1.25]``; if a clip still
      overflows at ``1.25x``, an optional LLM shortener rewrites the line more concisely
      and retries synthesis before falling back to bounded trimming.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path

from streamsense.audio.extract import load_audio, save_wav
from streamsense.io.ffmpeg_ops import run_ffmpeg

log = logging.getLogger(__name__)

MIN_ATEMPO = 0.85
MAX_ATEMPO = 1.25

SynthesizeFn = Callable[[str, Path], Path]
ShortenFn = Callable[[str, float], str]


def clamp_atempo(ratio: float) -> float:
    """Clamp an FFmpeg ``atempo`` factor strictly inside ``[0.85, 1.25]``."""
    return min(MAX_ATEMPO, max(MIN_ATEMPO, float(ratio)))


def compute_fit_atempo(synth_duration_s: float, target_duration_s: float) -> float:
    """Compute bounded ``atempo`` factor to fit ``synth_duration_s`` into ``target_duration_s``.

    When synthesized speech is already shorter than or equal to ``target_duration_s``,
    we keep ``1.0`` (natural pace) and pad trailing silence instead of slowing speech down.
    """
    if synth_duration_s <= 0 or target_duration_s <= 0:
        return 1.0
    if synth_duration_s <= target_duration_s:
        return 1.0
    return clamp_atempo(synth_duration_s / target_duration_s)


def apply_atempo(in_wav: str | Path, out_wav: str | Path, tempo: float, *, sr: int = 48000) -> Path:
    """Time-scale ``in_wav`` by ``tempo`` (clamped to ``[0.85, 1.25]``) via FFmpeg ``atempo``."""
    bounded = clamp_atempo(tempo)
    src = Path(in_wav)
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            f"atempo={bounded:.4f}",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def time_fit_segment_audio(
    text: str,
    target_duration_s: float,
    out_wav: str | Path,
    *,
    synthesize_fn: SynthesizeFn,
    shorten_fn: ShortenFn | None = None,
    sr: int = 48000,
) -> tuple[Path, bool, float]:
    """Synthesize and time-fit ``text`` to ``target_duration_s``.

    Returns ``(out_wav_path, was_shortened, applied_atempo)``.
    """
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    target_samples = max(1, int(round(target_duration_s * sr)))
    was_shortened = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_wav = synthesize_fn(text, tmp_dir / "raw.wav")
        y, orig_sr = load_audio(raw_wav, sr=sr, mono=True)
        synth_dur = len(y) / float(orig_sr)

        if synth_dur / max(target_duration_s, 1e-3) > MAX_ATEMPO and shorten_fn is not None:
            short_text = shorten_fn(text, target_duration_s).strip()
            if short_text and short_text != text.strip():
                was_shortened = True
                raw_wav = synthesize_fn(short_text, tmp_dir / "raw_short.wav")
                y, orig_sr = load_audio(raw_wav, sr=sr, mono=True)
                synth_dur = len(y) / float(orig_sr)

        tempo = compute_fit_atempo(synth_dur, target_duration_s)
        if abs(tempo - 1.0) > 0.02:
            fitted_wav = apply_atempo(raw_wav, tmp_dir / "fitted.wav", tempo, sr=sr)
            y, _ = load_audio(fitted_wav, sr=sr, mono=True)

        # Pad trailing silence or fade-trim if slightly over target_samples
        if len(y) < target_samples:
            padded = y.tolist() + [0.0] * (target_samples - len(y))
            import numpy as np

            y_final = np.asarray(padded, dtype=np.float32)
        else:
            y_final = y[:target_samples].copy()
            fade = min(int(0.015 * sr), len(y_final) // 4)
            if fade > 0:
                import numpy as np

                y_final[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        save_wav(dst, y_final, sr)

    return dst, was_shortened, round(tempo, 4)
