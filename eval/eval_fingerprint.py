"""Evaluate Shazam-style audio fingerprint robustness across 100 tracks & distortions.

Distortions tested on 10 s cropped queries:
    1. ``clean_10s_cut``: random 10 s crop
    2. ``noise_10db``: 10 s crop + additive noise at 10 dB SNR
    3. ``mp3_64kbps``: 10 s crop re-encoded to MP3 64 kbps via FFmpeg
    4. ``speed_plus_3pct``: 10 s crop sped up by +3% (``atempo=1.03``)
    5. ``speed_minus_3pct``: 10 s crop slowed down by -3% (``atempo=0.97``)
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from eval._metrics_io import update_metrics_json
from streamsense.audio.extract import load_audio, save_wav
from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.logging_setup import setup_logging

log = logging.getLogger("eval_fingerprint")


def _synthesize_track(track_idx: int, *, duration_s: float = 25.0, sr: int = 16000) -> np.ndarray:
    """Generate a distinct multi-note melodic + percussive track with deterministic seed."""
    rng = np.random.default_rng(1000 + track_idx)
    n_samples = int(duration_s * sr)
    t = np.linspace(0, duration_s, n_samples, endpoint=False, dtype=np.float32)
    sig = np.zeros(n_samples, dtype=np.float32)

    # 25 distinct 1-second musical motif steps with unique chords + transients
    step_len = sr
    freqs_pool = np.linspace(180.0, 2600.0, 48)
    for sec in range(int(duration_s)):
        s0 = sec * step_len
        s1 = min(n_samples, s0 + step_len)
        lt = t[s0:s1] - t[s0]
        chosen = rng.choice(freqs_pool, size=4, replace=False)
        env = np.exp(-lt * rng.uniform(1.2, 3.5)).astype(np.float32)
        note = sum(
            (0.25 / (k + 1)) * np.sin(2 * np.pi * f * lt + rng.uniform(0, 2 * np.pi))
            for k, f in enumerate(chosen)
        )
        sig[s0:s1] += note * env

    # Add light broadband texture so spectral peaks are crisp and varied
    sig += 0.04 * rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    peak = float(np.max(np.abs(sig)))
    return (0.85 * sig / max(peak, 1e-6)).astype(np.float32)


def _add_noise_snr(clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, size=len(clean)).astype(np.float32)
    p_c = float(np.mean(clean**2)) + 1e-12
    p_n = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(p_c / (p_n * (10.0 ** (snr_db / 10.0))))
    return (clean + scale * noise).astype(np.float32)


def _ffmpeg_transform_wav(in_arr: np.ndarray, sr: int, tmp_dir: Path, kind: str) -> np.ndarray:
    src = tmp_dir / "q_in.wav"
    save_wav(src, in_arr, sr)
    if kind == "mp3_64kbps":
        mp3 = tmp_dir / "q.mp3"
        out_wav = tmp_dir / "q_mp3.wav"
        run_ffmpeg(["-i", str(src), "-b:a", "64k", str(mp3)])
        run_ffmpeg(["-i", str(mp3), "-ar", str(sr), "-ac", "1", str(out_wav)])
        arr, _ = load_audio(out_wav, sr=sr, mono=True)
        return arr
    if kind == "speed_plus_3pct":
        out_wav = tmp_dir / "q_fast.wav"
        run_ffmpeg(["-i", str(src), "-af", "atempo=1.03", "-ar", str(sr), "-ac", "1", str(out_wav)])
        arr, _ = load_audio(out_wav, sr=sr, mono=True)
        return arr
    if kind == "speed_minus_3pct":
        out_wav = tmp_dir / "q_slow.wav"
        run_ffmpeg(["-i", str(src), "-af", "atempo=0.97", "-ar", str(sr), "-ac", "1", str(out_wav)])
        arr, _ = load_audio(out_wav, sr=sr, mono=True)
        return arr
    if kind == "speed_resample_3pct":
        # Resampling speed change shifts both tempo and pitch (e.g. 24->25 fps PAL telecine)
        out_wav = tmp_dir / "q_pal.wav"
        run_ffmpeg(
            [
                "-i",
                str(src),
                "-af",
                f"asetrate={int(sr * 1.03)},aresample={sr}",
                "-ac",
                "1",
                str(out_wav),
            ]
        )
        arr, _ = load_audio(out_wav, sr=sr, mono=True)
        return arr
    return in_arr


def evaluate_fingerprint_robustness(
    *,
    num_tracks: int = 100,
    num_queries: int = 20,
    query_duration_s: float = 10.0,
) -> dict[str, Any]:
    """Index ``num_tracks`` tracks and evaluate Recall@1/5 across 5 query conditions."""
    sr = 16000
    idx = FingerprintIndex()
    tracks: dict[str, np.ndarray] = {}
    total_hashes = 0

    t_index0 = time.perf_counter()
    for i in range(num_tracks):
        tid = f"track_{i:03d}"
        wav = _synthesize_track(i, duration_s=25.0, sr=sr)
        tracks[tid] = wav
        total_hashes += idx.index_array(tid, wav, sr=sr)
    index_time_s = time.perf_counter() - t_index0

    rng = np.random.default_rng(2025)
    query_ids = [
        f"track_{int(i):03d}" for i in rng.choice(num_tracks, size=num_queries, replace=False)
    ]
    crop_len = int(query_duration_s * sr)
    conditions = (
        "clean_10s_cut",
        "noise_10db",
        "mp3_64kbps",
        "speed_plus_3pct",
        "speed_minus_3pct",
        "speed_resample_3pct",
    )

    results: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for cond in conditions:
            r1 = 0
            r5 = 0
            latencies_ms: list[float] = []
            for tid in query_ids:
                full = tracks[tid]
                start = int(rng.integers(sr, len(full) - crop_len - sr))
                crop = full[start : start + crop_len]
                if cond == "noise_10db":
                    query = _add_noise_snr(crop, 10.0, rng)
                elif cond in {"mp3_64kbps", "speed_plus_3pct", "speed_minus_3pct"}:
                    query = _ffmpeg_transform_wav(crop, sr, tmp_dir, cond)
                else:
                    query = crop

                t0 = time.perf_counter()
                matches = idx.identify_array(query, sr=sr, top_k=5, min_score=1)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                pred_ids = [m.track_id for m in matches]
                if pred_ids and pred_ids[0] == tid:
                    r1 += 1
                if tid in pred_ids:
                    r5 += 1

            results[cond] = {
                "recall_at_1": round(r1 / num_queries, 4),
                "recall_at_5": round(r5 / num_queries, 4),
                "mean_query_ms": round(float(np.mean(latencies_ms)), 2),
            }

    return {
        "index_tracks": num_tracks,
        "total_hashes": total_hashes,
        "index_build_s": round(index_time_s, 2),
        "num_queries": num_queries,
        "query_duration_s": query_duration_s,
        "conditions": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", type=int, default=100)
    p.add_argument("--queries", type=int, default=20)
    args = p.parse_args()
    setup_logging("INFO")

    payload = evaluate_fingerprint_robustness(num_tracks=args.tracks, num_queries=args.queries)
    update_metrics_json("fingerprint", payload)

    print(
        f"\n=== Fingerprint Robustness ({payload['index_tracks']} tracks, "
        f"{payload['total_hashes']} hashes, {payload['num_queries']} x 10s queries) ==="
    )
    print(f"{'Condition':<20} {'Recall@1':>10} {'Recall@5':>10} {'Query (ms)':>12}")
    print("-" * 56)
    for cond, stats in payload["conditions"].items():
        print(
            f"{cond:<20} {stats['recall_at_1']:>10.4f} "
            f"{stats['recall_at_5']:>10.4f} {stats['mean_query_ms']:>12.2f}"
        )


if __name__ == "__main__":
    main()
