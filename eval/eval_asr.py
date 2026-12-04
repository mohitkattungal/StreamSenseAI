"""Evaluate faster-whisper ASR (WER, CER, RTF) on Google FLEURS and Demucs separation impact.

Normaliser documented in ``streamsense.speech.asr.normalize_transcript_text``:
    Unicode NFC -> lowercase -> strip punctuation (preserving Devanagari U+0900..U+097F)
    -> collapse whitespace.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import jiwer
import numpy as np

from eval._metrics_io import update_metrics_json
from streamsense.audio.extract import resample_audio, save_wav
from streamsense.audio.separate import separate_stems
from streamsense.logging_setup import setup_logging
from streamsense.speech.asr import (
    _get_whisper_model,
    normalize_transcript_text,
    resolve_asr_device_and_compute,
    transcribe_audio,
)

log = logging.getLogger("eval_asr")

FLEURS_CONFIGS: dict[str, str] = {
    "en": "en_us",
    "hi": "hi_in",
    "mr": "mr_in",
}


def _load_fleurs_samples(lang: str, limit: int) -> list[tuple[np.ndarray, int, str]]:
    """Stream ``limit`` test utterances directly from Google FLEURS (CC-BY 4.0) TSV + tar.gz."""
    import io
    import tarfile

    import requests
    import soundfile as sf

    cfg_name = FLEURS_CONFIGS[lang]
    cache_dir = Path(".cache/fleurs") / cfg_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = cache_dir / "test_meta.tsv"
    base_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg_name}"

    if not meta_file.exists():
        resp = requests.get(f"{base_url}/test.tsv", timeout=60)
        resp.raise_for_status()
        meta_file.write_text(resp.text, encoding="utf-8")

    ref_by_name: dict[str, str] = {}
    for line in meta_file.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 4:
            ref_by_name[cols[1].strip()] = cols[2].strip() or cols[3].strip()

    # Reuse cached WAVs if enough exist
    cached_wavs = sorted(cache_dir.glob("*.wav"))
    samples: list[tuple[np.ndarray, int, str]] = []
    for wav_p in cached_wavs:
        if wav_p.name in ref_by_name:
            arr, sr = sf.read(str(wav_p), dtype="float32")
            if arr.ndim == 2:
                arr = np.mean(arr, axis=1)
            samples.append((arr.astype(np.float32), int(sr), ref_by_name[wav_p.name]))
            if len(samples) >= limit:
                return samples

    # Stream tar.gz until we have `limit` matched utterances
    with requests.get(f"{base_url}/audio/test.tar.gz", stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                if fname not in ref_by_name:
                    continue
                dst_wav = cache_dir / fname
                if not dst_wav.exists():
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    raw_bytes = extracted.read()
                    dst_wav.write_bytes(raw_bytes)
                arr, sr = sf.read(io.BytesIO(dst_wav.read_bytes()), dtype="float32")
                if arr.ndim == 2:
                    arr = np.mean(arr, axis=1)
                if not any(fname == p.name for p in cached_wavs):
                    samples.append((arr.astype(np.float32), int(sr), ref_by_name[fname]))
                if len(samples) >= limit:
                    break
    return samples[:limit]


def _make_music_bed(duration_s: float, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False, dtype=np.float32)
    chords = sum(0.18 * np.sin(2 * np.pi * f * t) for f in (220.0, 277.18, 329.63, 440.0))
    beat = (np.exp(-((t % 0.5) * 18.0)) * np.sin(2 * np.pi * 75.0 * t)).astype(np.float32)
    sig = chords + 0.35 * beat
    return (0.6 * sig / max(float(np.max(np.abs(sig))), 1e-6)).astype(np.float32)


def _mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    p_c = float(np.mean(clean**2)) + 1e-12
    p_n = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(p_c / (p_n * (10.0 ** (snr_db / 10.0))))
    return (clean + scale * noise).astype(np.float32)


def evaluate_model_on_samples(
    samples: list[tuple[np.ndarray, int, str]],
    *,
    lang: str,
    model_size: str,
    use_demucs: bool = False,
    mix_music_snr_db: float | None = None,
) -> dict[str, Any]:
    """Run ``faster-whisper`` over ``samples`` and compute WER, CER, and RTF."""
    dev, ct = resolve_asr_device_and_compute("cpu", "int8")
    _get_whisper_model(model_size, dev, ct)  # warm model cache outside RTF loop

    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    total_proc_s = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, (arr, sr, ref_text) in enumerate(samples):
            wav_16k = resample_audio(arr, sr, 16000) if sr != 16000 else arr
            dur_s = len(wav_16k) / 16000.0
            total_audio_s += dur_s

            if mix_music_snr_db is not None:
                bed = _make_music_bed(dur_s + 0.1, 16000)[: len(wav_16k)]
                wav_16k = _mix_at_snr(wav_16k, bed, mix_music_snr_db)

            wav_path = tmp_dir / f"utt_{idx:03d}.wav"
            save_wav(wav_path, wav_16k, 16000)

            asr_input = wav_path
            t0 = time.perf_counter()
            if use_demucs:
                sep = separate_stems(wav_path, tmp_dir / f"sep_{idx:03d}", backend="htdemucs")
                asr_input = Path(sep.vocals_path)
            segs = transcribe_audio(
                asr_input,
                model_size=model_size,
                language=lang,
                compute_type="int8",
                device="cpu",
                vad_filter=True,
                beam_size=1,
                word_timestamps=False,
            )
            total_proc_s += time.perf_counter() - t0

            hyp_raw = " ".join(s.text for s in segs).strip()
            ref_norm = normalize_transcript_text(ref_text)
            hyp_norm = normalize_transcript_text(hyp_raw)
            if ref_norm:
                refs.append(ref_norm)
                hyps.append(hyp_norm if hyp_norm else "")

    wer_val = float(jiwer.wer(refs, hyps)) if refs else 1.0
    cer_val = float(jiwer.cer(refs, hyps)) if refs else 1.0
    rtf = total_proc_s / max(total_audio_s, 1e-6)
    return {
        "model": model_size,
        "language": lang,
        "num_utterances": len(refs),
        "audio_duration_s": round(total_audio_s, 2),
        "process_time_s": round(total_proc_s, 2),
        "rtf": round(rtf, 4),
        "wer": round(wer_val, 4),
        "cer": round(cer_val, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--langs", default="en,hi,mr")
    p.add_argument("--models", default="tiny,base,small")
    p.add_argument("--limit", type=int, default=20, help="Utterances per language from FLEURS")
    p.add_argument("--sep-limit", type=int, default=8, help="Utterances for Demucs ablation")
    args = p.parse_args()
    setup_logging("INFO")

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]

    dataset_cache: dict[str, list[tuple[np.ndarray, int, str]]] = {}
    for lang in langs:
        log.info("Streaming %d FLEURS (%s) test utterances...", args.limit, FLEURS_CONFIGS[lang])
        dataset_cache[lang] = _load_fleurs_samples(lang, args.limit)

    model_rows: list[dict[str, Any]] = []
    for lang in langs:
        for model_size in models:
            row = evaluate_model_on_samples(dataset_cache[lang], lang=lang, model_size=model_size)
            model_rows.append(row)

    # With vs without Demucs separation on 5 dB music-mixed English subset
    sep_subset = dataset_cache[langs[0]][: args.sep_limit]
    sep_without = evaluate_model_on_samples(
        sep_subset,
        lang=langs[0],
        model_size="base" if "base" in models else models[0],
        use_demucs=False,
        mix_music_snr_db=5.0,
    )
    sep_with = evaluate_model_on_samples(
        sep_subset,
        lang=langs[0],
        model_size="base" if "base" in models else models[0],
        use_demucs=True,
        mix_music_snr_db=5.0,
    )

    payload = {
        "dataset": "google/fleurs (test split)",
        "normalizer": (
            "Unicode NFC -> lowercase -> strip punctuation "
            "(keep Devanagari U+0900..U+097F) -> collapse spaces"
        ),
        "der": None,
        "der_note": (
            "Skipped for FLEURS (single-speaker utterances, no RTTM ground truth); "
            "unit-tested on synthetic multi-speaker turns."
        ),
        "results": model_rows,
        "demucs_ablation_5db_music": {
            "without_separation": sep_without,
            "with_htdemucs": sep_with,
        },
    }
    update_metrics_json("asr", payload)

    print("\n=== ASR Evaluation (Google FLEURS test subset) ===")
    print(f"{'Lang':<6} {'Model':<8} {'Utts':>5} {'WER':>8} {'CER':>8} {'RTF':>8}")
    print("-" * 47)
    for r in model_rows:
        print(
            f"{r['language']:<6} {r['model']:<8} {r['num_utterances']:>5} "
            f"{r['wer']:>8.4f} {r['cer']:>8.4f} {r['rtf']:>8.3f}"
        )

    print("\n=== Demucs Separation Ablation (5 dB music mixture) ===")
    print(f"Without separation : WER={sep_without['wer']:.4f}, CER={sep_without['cer']:.4f}")
    print(f"With htdemucs      : WER={sep_with['wer']:.4f}, CER={sep_with['cer']:.4f}")


if __name__ == "__main__":
    main()
