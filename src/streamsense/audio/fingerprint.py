"""Shazam-style audio landmark fingerprinting from scratch (STFT peaks + constellation hashing).

Why this design:
    * Storing exact raw waveforms does not scale to 100+ tracks and fails under
      cropping, MP3 compression, or background noise.
    * Instead, we extract local-maximum time-frequency spectrogram peaks (constellation
      points), pair each anchor ``(f1, t1)`` with nearby target peaks ``(f2, t2)`` into
      compact integer hashes ``(f1, f2, dt)``, and query via **offset-histogram voting**.
    * Because ``dt = t2 - t1`` and frequencies ``f1, f2`` are invariant to cropping and
      robust to noise/compression, a 10 s clip produces a sharp spike at the true time
      offset ``t_db - t_q``. Conversely, large speed changes scale both ``f`` and ``dt``
      linearly, which is a well-known limitation we measure and document explicitly.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import maximum_filter

from streamsense.audio.extract import load_audio
from streamsense.schemas import FingerprintMatch

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256  # 16 ms/frame at 16 kHz -> 62.5 frames/s
PEAK_NEIGHBORHOOD = (15, 11)  # (freq_bins, time_frames)
FAN_OUT = 7
DT_MIN = 2
DT_MAX = 45
DF_MAX = 96


@dataclass(frozen=True)
class FingerprintConfig:
    """Hyperparameters controlling STFT landmark extraction and constellation pairing."""

    sr: int = SAMPLE_RATE
    n_fft: int = N_FFT
    hop_length: int = HOP_LENGTH
    freq_neighborhood: int = PEAK_NEIGHBORHOOD[0]
    time_neighborhood: int = PEAK_NEIGHBORHOOD[1]
    min_peak_db: float = -42.0
    percentile_floor: float = 76.0
    fan_out: int = FAN_OUT
    dt_min: int = DT_MIN
    dt_max: int = DT_MAX
    df_max: int = DF_MAX


DEFAULT_FINGERPRINT_CFG = FingerprintConfig()


def pack_hash(f1: int, f2: int, dt: int) -> int:
    """Pack ``(f1, f2, dt)`` into a deterministic 30-bit unsigned integer."""
    return ((f1 & 0x3FF) << 20) | ((f2 & 0x3FF) << 10) | (dt & 0x3FF)


def extract_constellation_peaks(
    audio: np.ndarray,
    *,
    cfg: FingerprintConfig = DEFAULT_FINGERPRINT_CFG,
) -> list[tuple[int, int]]:
    """Extract ``(freq_bin, time_frame)`` local-maximum peaks from the STFT log-magnitude."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = np.mean(mono, axis=0)
    if len(mono) < cfg.n_fft:
        return []

    stft = np.abs(librosa.stft(mono, n_fft=cfg.n_fft, hop_length=cfg.hop_length))
    if stft.size == 0 or float(np.max(stft)) < 1e-8:
        return []

    log_spec = librosa.amplitude_to_db(stft, ref=np.max)
    local_max = maximum_filter(
        log_spec,
        size=(cfg.freq_neighborhood, cfg.time_neighborhood),
        mode="constant",
        cval=-120.0,
    )
    thresh = max(cfg.min_peak_db, float(np.percentile(log_spec, cfg.percentile_floor)))
    is_peak = (log_spec == local_max) & (log_spec >= thresh)
    freq_idx, time_idx = np.where(is_peak)
    # Sort chronologically by time_frame, then freq_bin
    peaks = sorted(
        zip(freq_idx.tolist(), time_idx.tolist(), strict=True), key=lambda x: (x[1], x[0])
    )
    return [(int(f), int(t)) for f, t in peaks]


def generate_landmark_hashes(
    audio: np.ndarray,
    *,
    cfg: FingerprintConfig = DEFAULT_FINGERPRINT_CFG,
) -> list[tuple[int, int]]:
    """Generate ``(hash_int, anchor_time_frame)`` pairs from audio waveform."""
    peaks = extract_constellation_peaks(audio, cfg=cfg)
    hashes: list[tuple[int, int]] = []
    n_peaks = len(peaks)
    for i in range(n_peaks):
        f1, t1 = peaks[i]
        paired = 0
        for j in range(i + 1, n_peaks):
            f2, t2 = peaks[j]
            dt = t2 - t1
            if dt < cfg.dt_min:
                continue
            if dt > cfg.dt_max:
                break
            if abs(f2 - f1) > cfg.df_max:
                continue
            hashes.append((pack_hash(f1, f2, dt), t1))
            paired += 1
            if paired >= cfg.fan_out:
                break
    return hashes


class FingerprintIndex:
    """Inverted-index audio fingerprint store backed by in-memory dict or SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        cfg: FingerprintConfig = DEFAULT_FINGERPRINT_CFG,
    ) -> None:
        self.cfg = cfg
        self.db_path = Path(db_path) if db_path is not None else None
        self._inverted: dict[int, list[tuple[str, int]]] = defaultdict(list)
        self._track_hash_counts: dict[str, int] = {}
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS tracks (track_id TEXT PRIMARY KEY, num_hashes INTEGER)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS hashes "
            "(hash INTEGER NOT NULL, track_id TEXT NOT NULL, offset_frame INTEGER NOT NULL)"
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_hashes_hash ON hashes(hash)")
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection if persistent."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @property
    def num_tracks(self) -> int:
        if self._conn is not None:
            with self._lock:
                row = self._conn.execute("SELECT COUNT(*) FROM tracks").fetchone()
            return int(row[0]) if row else 0
        return len(self._track_hash_counts)

    def index_array(self, track_id: str, audio: np.ndarray, *, sr: int = SAMPLE_RATE) -> int:
        """Fingerprint an in-memory waveform and store its hashes under ``track_id``."""
        if sr != self.cfg.sr:
            audio = librosa.resample(
                np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=self.cfg.sr
            )
        hashes = generate_landmark_hashes(audio, cfg=self.cfg)
        if self._conn is not None:
            with self._lock:
                self._conn.execute("DELETE FROM hashes WHERE track_id = ?", (track_id,))
                self._conn.execute(
                    "INSERT OR REPLACE INTO tracks(track_id, num_hashes) VALUES (?, ?)",
                    (track_id, len(hashes)),
                )
                self._conn.executemany(
                    "INSERT INTO hashes(hash, track_id, offset_frame) VALUES (?, ?, ?)",
                    [(h, track_id, t) for h, t in hashes],
                )
                self._conn.commit()
        else:
            for h, t in hashes:
                self._inverted[h].append((track_id, t))
            self._track_hash_counts[track_id] = len(hashes)
        return len(hashes)

    def index_audio(self, track_id: str, path: str | Path) -> int:
        """Load ``path`` at 16 kHz mono, extract landmark hashes, and add to index."""
        audio, sr = load_audio(path, sr=self.cfg.sr, mono=True)
        n = self.index_array(track_id, audio, sr=sr)
        log.debug("Indexed %s -> %d landmark hashes", track_id, n)
        return n

    def _lookup_hashes(self, hash_values: set[int]) -> dict[int, list[tuple[str, int]]]:
        if self._conn is None:
            return {h: self._inverted[h] for h in hash_values if h in self._inverted}

        hits: dict[int, list[tuple[str, int]]] = defaultdict(list)
        h_list = list(hash_values)
        chunk = 500
        with self._lock:
            for i in range(0, len(h_list), chunk):
                sub = h_list[i : i + chunk]
                placeholders = ",".join("?" for _ in sub)
                sql = (
                    "SELECT hash, track_id, offset_frame FROM hashes "
                    f"WHERE hash IN ({placeholders})"
                )
                rows = self._conn.execute(sql, sub).fetchall()
                for h_val, tid, off in rows:
                    hits[int(h_val)].append((str(tid), int(off)))
        return hits

    def identify_array(
        self,
        audio: np.ndarray,
        *,
        sr: int = SAMPLE_RATE,
        top_k: int = 5,
        min_score: int = 2,
    ) -> list[FingerprintMatch]:
        """Identify ``audio`` against the index using offset-histogram voting."""
        if sr != self.cfg.sr:
            audio = librosa.resample(
                np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=self.cfg.sr
            )
        q_hashes = generate_landmark_hashes(audio, cfg=self.cfg)
        if not q_hashes:
            return []

        unique_hashes = {h for h, _ in q_hashes}
        db_hits = self._lookup_hashes(unique_hashes)

        votes: dict[str, Counter[int]] = defaultdict(Counter)
        for h_q, t_q in q_hashes:
            for tid, t_db in db_hits.get(h_q, ()):
                delta = t_db - t_q
                votes[tid][delta] += 1

        matches: list[FingerprintMatch] = []
        n_q = max(1, len(q_hashes))
        sec_per_frame = self.cfg.hop_length / float(self.cfg.sr)

        for tid, counter in votes.items():
            best_offset, exact_count = counter.most_common(1)[0]
            # Smooth +/-1 frame to absorb slight window-boundary shifts
            smoothed_score = (
                exact_count + counter.get(best_offset - 1, 0) + counter.get(best_offset + 1, 0)
            )
            if smoothed_score < min_score:
                continue
            conf = min(1.0, smoothed_score / float(n_q))
            matches.append(
                FingerprintMatch(
                    track_id=tid,
                    score=int(smoothed_score),
                    offset_frames=int(best_offset),
                    offset_s=round(best_offset * sec_per_frame, 3),
                    confidence=round(conf, 4),
                )
            )

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def identify(
        self,
        path: str | Path,
        *,
        top_k: int = 5,
        min_score: int = 2,
    ) -> list[FingerprintMatch]:
        """Load query audio ``path`` and return top-k :class:`FingerprintMatch` candidates."""
        audio, sr = load_audio(path, sr=self.cfg.sr, mono=True)
        return self.identify_array(audio, sr=sr, top_k=top_k, min_score=min_score)
