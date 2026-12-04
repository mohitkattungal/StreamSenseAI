"""Audio extraction, resampling, and peak normalisation utilities.

Why this design:
    * Downstream models operate at different native sample rates: ASR and fingerprinting
      expect 16 kHz mono, whereas Demucs separation and OTT final muxing expect 48 kHz
      (or 44.1 kHz) stereo.
    * Centralising extraction + torchaudio/librosa resampling + peak normalisation avoids
      silent sample-rate mismatches and clipping across modules.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from streamsense.io.ffmpeg_ops import extract_audio as ffmpeg_extract_audio

log = logging.getLogger(__name__)


def peak_normalize(audio: np.ndarray, *, target_peak: float = 0.98) -> np.ndarray:
    """Scale waveform so its maximum absolute sample equals ``target_peak`` (if non-silent)."""
    if audio.size == 0:
        return audio.astype(np.float32)
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-8:
        return arr
    return (arr * (target_peak / peak)).astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D ``(T,)`` or 2D ``(C, T)`` float32 audio using ``torchaudio``."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    was_1d = tensor.ndim == 1
    if was_1d:
        tensor = tensor.unsqueeze(0)
    resampled = torchaudio.functional.resample(tensor, orig_freq=orig_sr, new_freq=target_sr)
    out = resampled.squeeze(0).numpy() if was_1d else resampled.numpy()
    return np.asarray(out, dtype=np.float32)


def load_audio(
    path: str | Path,
    *,
    sr: int | None = 16000,
    mono: bool = True,
    normalize_peak: bool = False,
) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 numpy array, optionally downmixing and resampling.

    Returns ``(samples, sample_rate)`` where ``samples`` has shape ``(T,)`` if
    ``mono=True`` or ``(C, T)`` if ``mono=False``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    data, orig_sr = sf.read(str(src), dtype="float32", always_2d=True)
    # soundfile returns (T, C); transpose to (C, T)
    channels_first = data.T

    if mono:
        waveform: np.ndarray = np.mean(channels_first, axis=0)
    else:
        waveform = channels_first

    out_sr = orig_sr
    if sr is not None and orig_sr != sr:
        waveform = resample_audio(waveform, orig_sr, sr)
        out_sr = sr

    if normalize_peak:
        waveform = peak_normalize(waveform)

    return waveform.astype(np.float32), int(out_sr)


def save_wav(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    """Write 1D ``(T,)`` or 2D ``(C, T)`` float32 audio to a 16-bit PCM WAV file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Convert (C, T) -> (T, C) for soundfile
        arr = arr.T
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(dst), arr, sr, subtype="PCM_16")
    return dst


def prepare_audio_tracks(
    media_path: str | Path,
    out_dir: str | Path,
    *,
    analysis_sr: int = 16000,
    broadcast_sr: int = 48000,
    normalize_analysis_peak: bool = True,
) -> tuple[Path, Path]:
    """Extract both 16 kHz mono (analysis) and 48 kHz stereo (broadcast mux) WAVs."""
    src = Path(media_path)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    analysis_wav = dst_dir / f"{src.stem}_16k_mono.wav"
    broadcast_wav = dst_dir / f"{src.stem}_48k_stereo.wav"

    ffmpeg_extract_audio(src, analysis_wav, sr=analysis_sr, mono=True)
    if normalize_analysis_peak:
        y, sr = load_audio(analysis_wav, sr=analysis_sr, mono=True, normalize_peak=True)
        save_wav(analysis_wav, y, sr)

    ffmpeg_extract_audio(src, broadcast_wav, sr=broadcast_sr, mono=False)
    log.info(
        "Prepared analysis (%s) and broadcast (%s) WAVs", analysis_wav.name, broadcast_wav.name
    )
    return analysis_wav, broadcast_wav
