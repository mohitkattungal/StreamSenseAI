"""Evaluate audio enhancement (noisereduce), separation (htdemucs), and event classification.

Measures:
    * SI-SDR improvement (dB) at 0 / 5 / 10 dB SNR for noise reduction and source separation.
    * Per-class Precision / Recall / F1 for the 4-class audio event classifier.
    * Writes metrics to ``reports/metrics.json`` under ``"audio_enhancement"`` and
      ``"audio_classification"``.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from eval._metrics_io import update_metrics_json
from streamsense.audio.classify import classify_audio_events
from streamsense.audio.enhance import compute_si_sdr, reduce_noise_array
from streamsense.audio.extract import load_audio, save_wav
from streamsense.audio.separate import separate_stems
from streamsense.logging_setup import setup_logging
from streamsense.schemas import AudioSegmentClass

log = logging.getLogger("eval_separation")


def _make_speech_like(duration_s: float = 4.0, sr: int = 16000, seed: int = 42) -> np.ndarray:
    """Deterministic speech-like harmonic + syllabic formant signal (zero-copyright)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False, dtype=np.float32)
    f0 = 135.0 + 25.0 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    glottal = (
        0.5 * np.sin(phase)
        + 0.35 * np.sin(2 * phase)
        + 0.2 * np.sin(3 * phase)
        + 0.1 * np.sin(5 * phase)
    )
    # Syllabic amplitude bursts (~3.5 Hz) with short pauses
    syllables = np.maximum(0.0, np.sin(2 * np.pi * 2.4 * t) + 0.25 * np.sin(2 * np.pi * 4.7 * t))
    syllables = (syllables**1.6).astype(np.float32)
    jitter = 1.0 + 0.03 * rng.standard_normal(len(t)).astype(np.float32)
    sig = glottal * syllables * jitter
    peak = float(np.max(np.abs(sig)))
    return (0.7 * sig / max(peak, 1e-6)).astype(np.float32)


def _make_music_bed(duration_s: float = 4.0, sr: int = 16000) -> np.ndarray:
    """Deterministic harmonic chord + percussive pulse music bed."""
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False, dtype=np.float32)
    chords = np.zeros_like(t)
    for freq in (220.0, 277.18, 329.63, 440.0):
        chords += 0.2 * np.sin(2 * np.pi * freq * t)
    beat = (np.exp(-((t % 0.5) * 18.0)) * np.sin(2 * np.pi * 75.0 * t)).astype(np.float32)
    sig = chords + 0.4 * beat
    return (0.6 * sig / max(float(np.max(np.abs(sig))), 1e-6)).astype(np.float32)


def _make_applause(duration_s: float = 2.0, sr: int = 16000, seed: int = 99) -> np.ndarray:
    """Broadband applause/crowd-like dense transient noise."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    t = np.linspace(0, duration_s, n, endpoint=False, dtype=np.float32)
    env = 0.75 + 0.25 * np.sin(2 * np.pi * 1.5 * t)
    sig = noise * env
    return (0.45 * sig / max(float(np.max(np.abs(sig))), 1e-6)).astype(np.float32)


def _mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale ``noise`` so ``clean / noise`` equals ``snr_db`` and return mixture."""
    p_clean = float(np.mean(clean**2)) + 1e-12
    p_noise = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(p_clean / (p_noise * (10.0 ** (snr_db / 10.0))))
    return (clean + scale * noise).astype(np.float32)


def evaluate_enhancement_and_separation(*, run_demucs: bool = True) -> dict[str, Any]:
    """Compute SI-SDR before/after at 0/5/10 dB SNR for noisereduce and separation."""
    sr = 16000
    clean = _make_speech_like(duration_s=4.0, sr=sr, seed=42)
    rng = np.random.default_rng(7)
    stationary_noise = rng.normal(0.0, 1.0, size=len(clean)).astype(np.float32)
    music_bed = _make_music_bed(duration_s=4.0, sr=sr)

    enhance_rows: list[dict[str, Any]] = []
    sep_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for snr_db in (0, 5, 10):
            # 1. Noise reduction (noisereduce)
            noisy = _mix_at_snr(clean, stationary_noise, snr_db)
            in_sdr = compute_si_sdr(noisy, clean)
            denoised = reduce_noise_array(noisy, sr, backend="noisereduce", stationary=True)
            out_sdr = compute_si_sdr(denoised, clean)
            enhance_rows.append(
                {
                    "snr_db": snr_db,
                    "input_si_sdr_db": round(in_sdr, 3),
                    "output_si_sdr_db": round(out_sdr, 3),
                    "improvement_db": round(out_sdr - in_sdr, 3),
                }
            )

            # 2. Source separation (htdemucs or hpss_fallback)
            mix = _mix_at_snr(clean, music_bed, snr_db)
            mix_wav = tmp_dir / f"mix_{snr_db}.wav"
            save_wav(mix_wav, mix, sr)
            mix_sdr = compute_si_sdr(mix, clean)
            backend = "htdemucs" if run_demucs else "hpss_fallback"
            res = separate_stems(mix_wav, tmp_dir / f"sep_{snr_db}", backend=backend)
            voc, _ = load_audio(res.vocals_path, sr=sr, mono=True)
            sep_sdr = compute_si_sdr(voc[: len(clean)], clean[: len(voc)])
            sep_rows.append(
                {
                    "snr_db": snr_db,
                    "backend": backend,
                    "input_si_sdr_db": round(mix_sdr, 3),
                    "output_si_sdr_db": round(sep_sdr, 3),
                    "improvement_db": round(sep_sdr - mix_sdr, 3),
                }
            )

        # Save one P3 demo separation output
        demo_dir = Path("outputs/p3_demo")
        demo_mix = _mix_at_snr(clean, music_bed, 5)
        demo_wav = demo_dir / "sample_mix_5db.wav"
        save_wav(demo_wav, demo_mix, sr)
        separate_stems(demo_wav, demo_dir, backend="htdemucs" if run_demucs else "hpss_fallback")

    return {"noisereduce": enhance_rows, "separation": sep_rows}


def evaluate_audio_classifier() -> dict[str, Any]:
    """Compute per-class precision/recall/F1 on a 24-clip balanced synthetic test set."""
    sr = 16000
    classes = [
        AudioSegmentClass.SPEECH,
        AudioSegmentClass.MUSIC,
        AudioSegmentClass.SILENCE,
        AudioSegmentClass.APPLAUSE_CROWD,
    ]
    y_true: list[str] = []
    y_pred: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx in range(6):
            samples = {
                AudioSegmentClass.SPEECH: _make_speech_like(2.0, sr, seed=10 + idx),
                AudioSegmentClass.MUSIC: _make_music_bed(2.0, sr),
                AudioSegmentClass.SILENCE: np.random.default_rng(idx)
                .normal(0, 1e-4, 2 * sr)
                .astype(np.float32),
                AudioSegmentClass.APPLAUSE_CROWD: _make_applause(2.0, sr, seed=50 + idx),
            }
            for cls_lbl, wav_arr in samples.items():
                wav_p = tmp_dir / f"{cls_lbl.value}_{idx}.wav"
                save_wav(wav_p, wav_arr, sr)
                segs = classify_audio_events(wav_p, backend="dsp", window_s=2.0)
                pred_lbl = segs[0].label.value if segs else AudioSegmentClass.SILENCE.value
                y_true.append(cls_lbl.value)
                y_pred.append(pred_lbl)

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls_lbl in classes:
        c = cls_lbl.value
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p != c)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
        per_class[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)

    return {
        "num_clips": len(y_true),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--no-demucs", action="store_true", help="Use fast HPSS fallback instead of htdemucs"
    )
    args = p.parse_args()
    setup_logging("INFO")

    enh = evaluate_enhancement_and_separation(run_demucs=not args.no_demucs)
    clf = evaluate_audio_classifier()

    update_metrics_json("audio_enhancement", enh)
    update_metrics_json("audio_classification", clf)

    print("\n=== Audio Enhancement (noisereduce) SI-SDR ===")
    print(f"{'SNR (dB)':>8} {'Input SI-SDR':>14} {'Output SI-SDR':>15} {'Delta (dB)':>12}")
    for r in enh["noisereduce"]:
        print(
            f"{r['snr_db']:>8} {r['input_si_sdr_db']:>14.2f} "
            f"{r['output_si_sdr_db']:>15.2f} {r['improvement_db']:>+12.2f}"
        )

    print("\n=== Source Separation SI-SDR ===")
    print(
        f"{'SNR (dB)':>8} {'Backend':<14} "
        f"{'Input SI-SDR':>14} {'Output SI-SDR':>15} {'Delta (dB)':>12}"
    )
    for r in enh["separation"]:
        print(
            f"{r['snr_db']:>8} {r['backend']:<14} {r['input_si_sdr_db']:>14.2f} "
            f"{r['output_si_sdr_db']:>15.2f} {r['improvement_db']:>+12.2f}"
        )

    print(f"\n=== Audio Event Classification (macro F1 = {clf['macro_f1']:.4f}) ===")
    for cname, m in clf["per_class"].items():
        print(f"  - {cname:<16}: P={m['precision']:.3f}, R={m['recall']:.3f}, F1={m['f1']:.3f}")


if __name__ == "__main__":
    main()
