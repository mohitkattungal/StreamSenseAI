"""Speech/audio enhancement (noise reduction + loudness) and SI-SDR quality measurement.

Why this design:
    * Spectral gating via ``noisereduce`` runs reliably on CPU with zero native build
      requirements and handles both stationary hum and non-stationary background noise.
    * Optional ``deepfilternet`` backend is supported behind a clean flag with automatic
      fallback so the pipeline never breaks if optional native extensions are absent.
    * ``compute_si_sdr`` uses ``torchmetrics`` Scale-Invariant SDR, the standard blind
      source separation/enhancement metric invariant to overall volume scaling.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import noisereduce as nr
import numpy as np
import pyloudnorm as pyln
import torch
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio

from streamsense.audio.extract import load_audio, save_wav

log = logging.getLogger(__name__)

EnhanceBackend = Literal["noisereduce", "deepfilternet"]


def compute_si_sdr(estimate: np.ndarray, target: np.ndarray) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (dB) via ``torchmetrics``."""
    est = np.asarray(estimate, dtype=np.float32).reshape(-1)
    tgt = np.asarray(target, dtype=np.float32).reshape(-1)
    min_len = min(len(est), len(tgt))
    if min_len == 0:
        raise ValueError("Cannot compute SI-SDR on empty audio")
    val = scale_invariant_signal_distortion_ratio(
        torch.from_numpy(est[:min_len]),
        torch.from_numpy(tgt[:min_len]),
    )
    return float(val.item())


def normalize_lufs_array(
    audio: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -23.0,
) -> np.ndarray:
    """Loudness-normalise an audio array to ``target_lufs`` via ITU-R BS.1770 (``pyloudnorm``)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-7:
        return arr
    # pyloudnorm expects (T,) or (T, C)
    work = arr.T if arr.ndim == 2 else arr
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(work)
    if not np.isfinite(loudness) or loudness < -70.0:
        return arr
    normalized = pyln.normalize.loudness(work, loudness, target_lufs)
    peak = float(np.max(np.abs(normalized)))
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)
    out = normalized.T if arr.ndim == 2 else normalized
    return np.asarray(out, dtype=np.float32)


def reduce_noise_array(
    audio: np.ndarray,
    sr: int,
    *,
    backend: EnhanceBackend = "noisereduce",
    stationary: bool = False,
    prop_decrease: float = 0.85,
) -> np.ndarray:
    """Denoise a 1D ``(T,)`` waveform using ``noisereduce`` (or optional DeepFilterNet)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr

    if backend == "deepfilternet":
        try:
            from df.enhance import enhance as df_enhance
            from df.enhance import init_df

            model, df_state, _ = init_df()
            tensor = torch.from_numpy(arr).unsqueeze(0)
            enhanced = df_enhance(model, df_state, tensor).squeeze(0).numpy()
            return np.asarray(enhanced, dtype=np.float32)
        except ImportError:
            log.warning("DeepFilterNet not installed; falling back to noisereduce")

    denoised = nr.reduce_noise(
        y=arr,
        sr=sr,
        stationary=stationary,
        prop_decrease=prop_decrease,
    )
    return np.asarray(denoised, dtype=np.float32)


def enhance_audio(
    in_wav: str | Path,
    out_wav: str | Path,
    *,
    backend: EnhanceBackend = "noisereduce",
    stationary: bool = False,
    prop_decrease: float = 0.85,
    target_lufs: float | None = -23.0,
    sr: int = 16000,
) -> Path:
    """Denoise ``in_wav`` and optionally loudness-normalise, writing ``out_wav``."""
    audio, actual_sr = load_audio(in_wav, sr=sr, mono=True)
    cleaned = reduce_noise_array(
        audio,
        actual_sr,
        backend=backend,
        stationary=stationary,
        prop_decrease=prop_decrease,
    )
    if target_lufs is not None and len(cleaned) >= int(0.5 * actual_sr):
        cleaned = normalize_lufs_array(cleaned, actual_sr, target_lufs=target_lufs)
    save_wav(out_wav, cleaned, actual_sr)
    log.info("Enhanced audio -> %s (backend=%s, sr=%d)", out_wav, backend, actual_sr)
    return Path(out_wav)
