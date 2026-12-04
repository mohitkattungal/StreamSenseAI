"""Audio source separation (Demucs ``htdemucs`` with chunked overlap-add + lightweight fallback).

Why this design:
    * Separating dialogue/vocals from background music/SFX improves ASR accuracy in
      music-heavy scenes AND provides a clean background-only stem to mix underneath
      dubbed voice-overs (preserving soundtrack & crowd atmosphere).
    * Processing long audio in overlapping chunks (with linear crossfade) bounds RAM
      on CPU-only laptops; torch hub cache is directed to ``.cache/torch``.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Any, Literal

import librosa
import numpy as np
import torch

from streamsense.audio.extract import load_audio, resample_audio, save_wav
from streamsense.config import REPO_ROOT
from streamsense.schemas import SeparationResult

log = logging.getLogger(__name__)

SeparationBackend = Literal["htdemucs", "hpss_fallback"]


def _ensure_torch_cache() -> None:
    cache_dir = REPO_ROOT / ".cache" / "torch"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(cache_dir))
    torch.hub.set_dir(str(cache_dir))


def _to_stereo_44k(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Convert ``(T,)`` or ``(C, T)`` audio into ``(2, T_target)`` float32."""
    if audio.ndim == 1:
        stereo = np.stack([audio, audio], axis=0)
    elif audio.shape[0] == 1:
        stereo = np.repeat(audio, 2, axis=0)
    else:
        stereo = audio[:2]
    if sr != target_sr:
        stereo = resample_audio(stereo, sr, target_sr)
    return stereo.astype(np.float32)


def _overlap_add_chunks(
    chunks: list[tuple[int, int, np.ndarray]],
    total_samples: int,
    overlap_samples: int,
) -> np.ndarray:
    """Stitch ``(start, end, chunk[C, L])`` tensors with linear crossfades."""
    channels = chunks[0][2].shape[0]
    out = np.zeros((channels, total_samples), dtype=np.float32)
    weight = np.zeros((1, total_samples), dtype=np.float32)

    for idx, (start, end, data) in enumerate(chunks):
        length = end - start
        win = np.ones(length, dtype=np.float32)
        if overlap_samples > 0:
            fade = min(overlap_samples, length // 2)
            if idx > 0 and fade > 0:
                win[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if idx < len(chunks) - 1 and fade > 0:
                win[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        out[:, start:end] += data[:, :length] * win[None, :]
        weight[:, start:end] += win[None, :]

    return out / np.maximum(weight, 1e-6)


def _separate_hpss_fallback(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast zero-download spectral/HPSS fallback returning ``(vocals, background)``."""
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=0)
    stft = librosa.stft(mono, n_fft=1024, hop_length=256)
    harm, perc = librosa.decompose.hpss(stft, margin=2.0)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    speech_band = ((freqs >= 180.0) & (freqs <= 4200.0)).astype(np.float32)[:, None]
    vocal_stft = harm * speech_band
    bg_stft = stft - vocal_stft
    vocals = librosa.istft(vocal_stft, hop_length=256, length=len(mono)).astype(np.float32)
    background = librosa.istft(bg_stft, hop_length=256, length=len(mono)).astype(np.float32)
    return np.stack([vocals, vocals], axis=0), np.stack([background, background], axis=0)


@functools.lru_cache(maxsize=2)
def _get_demucs_model(model_name: str, resolved_device: str) -> Any:
    """Load and cache a Demucs model on ``resolved_device``."""
    _ensure_torch_cache()
    from demucs.pretrained import get_model

    model = get_model(model_name)
    model.to(resolved_device)
    model.eval()
    return model


def separate_stems(
    audio_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = "htdemucs",
    backend: SeparationBackend = "htdemucs",
    chunk_s: float = 20.0,
    overlap_s: float = 2.0,
    device: str = "auto",
) -> SeparationResult:
    """Separate ``audio_path`` into ``vocals.wav`` and ``background.wav`` stems."""
    src = Path(audio_path)
    dst_dir = Path(out_dir)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    vocals_path = dst_dir / f"{src.stem}_vocals.wav"
    bg_path = dst_dir / f"{src.stem}_background.wav"

    raw_audio, orig_sr = load_audio(src, sr=None, mono=False)
    duration_s = float(raw_audio.shape[-1]) / max(orig_sr, 1)

    if backend == "hpss_fallback":
        voc_st, bg_st = _separate_hpss_fallback(raw_audio, orig_sr)
        save_wav(vocals_path, voc_st, orig_sr)
        save_wav(bg_path, bg_st, orig_sr)
        return SeparationResult(
            vocals_path=str(vocals_path),
            background_path=str(bg_path),
            sample_rate=orig_sr,
            duration_s=round(duration_s, 4),
            model_name="hpss_fallback",
        )

    from demucs.apply import apply_model

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    model = _get_demucs_model(model_name, resolved_device)

    target_sr = int(model.samplerate)
    stereo = _to_stereo_44k(raw_audio, orig_sr, target_sr)
    total_samples = stereo.shape[1]

    chunk_samples = max(target_sr, int(chunk_s * target_sr))
    overlap_samples = min(chunk_samples // 3, int(overlap_s * target_sr))
    step = max(1, chunk_samples - overlap_samples)

    voc_idx = model.sources.index("vocals")
    voc_chunks: list[tuple[int, int, np.ndarray]] = []
    bg_chunks: list[tuple[int, int, np.ndarray]] = []

    with torch.no_grad():
        start = 0
        while start < total_samples:
            end = min(total_samples, start + chunk_samples)
            seg = torch.from_numpy(stereo[:, start:end]).unsqueeze(0).to(resolved_device)
            stems = apply_model(
                model,
                seg,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
                device=resolved_device,
            )[0]  # (num_sources, 2, L)
            voc = stems[voc_idx].cpu().numpy()
            bg = sum(stems[i].cpu().numpy() for i in range(len(model.sources)) if i != voc_idx)
            voc_chunks.append((start, end, voc))
            bg_chunks.append((start, end, np.asarray(bg, dtype=np.float32)))
            if end == total_samples:
                break
            start += step

    voc_full = _overlap_add_chunks(voc_chunks, total_samples, overlap_samples)
    bg_full = _overlap_add_chunks(bg_chunks, total_samples, overlap_samples)

    save_wav(vocals_path, voc_full, target_sr)
    save_wav(bg_path, bg_full, target_sr)
    log.info(
        "Separated %s (%.1fs) -> vocals=%s, background=%s (model=%s, device=%s)",
        src.name,
        duration_s,
        vocals_path.name,
        bg_path.name,
        model_name,
        resolved_device,
    )
    return SeparationResult(
        vocals_path=str(vocals_path),
        background_path=str(bg_path),
        sample_rate=target_sr,
        duration_s=round(duration_s, 4),
        model_name=model_name,
    )
