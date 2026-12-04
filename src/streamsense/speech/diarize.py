"""Speaker diarisation with pyannote -> speaker-embedding clustering -> energy VAD fallback.

Why this design:
    * ``pyannote.audio`` delivers state-of-the-art speaker diarisation, but requires a
      HuggingFace token and manual model licence acceptance.
    * To guarantee CPU-only / offline execution without gated tokens, we provide a
      fallback chain: ``pyannote`` -> ``speechbrain`` / MFCC+delta speaker embedding
      clustering (``AgglomerativeClustering`` on cosine distance) -> ``energy_fallback``
      VAD segmentation.
    * Merging speaker turns into ASR segments by **maximum temporal overlap** handles
      imperfect ASR/VAD boundary alignment cleanly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering

from streamsense.audio.extract import load_audio
from streamsense.config import Secrets
from streamsense.schemas import SpeakerTurn, TranscriptSegment

log = logging.getLogger(__name__)

DiarizeBackend = Literal["pyannote", "speechbrain", "energy_fallback"]


def _vad_active_windows(
    audio: np.ndarray,
    sr: int,
    *,
    win_s: float = 1.2,
    hop_s: float = 0.6,
    energy_thresh_db: float = -42.0,
) -> list[tuple[float, float, np.ndarray]]:
    """Return speech-active windows ``(start_s, end_s, samples)`` via RMS thresholding."""
    win_len = max(1, int(win_s * sr))
    hop_len = max(1, int(hop_s * sr))
    active: list[tuple[float, float, np.ndarray]] = []
    for start_idx in range(0, max(1, len(audio) - win_len // 2), hop_len):
        end_idx = min(len(audio), start_idx + win_len)
        seg = audio[start_idx:end_idx]
        if len(seg) < int(0.3 * sr):
            continue
        rms_db = 20.0 * np.log10(max(float(np.sqrt(np.mean(seg**2) + 1e-12)), 1e-9))
        if rms_db >= energy_thresh_db:
            active.append((start_idx / sr, end_idx / sr, seg))
    return active


def _merge_adjacent_turns(
    turns: list[SpeakerTurn], *, gap_tol_s: float = 0.35
) -> list[SpeakerTurn]:
    if not turns:
        return []
    ordered = sorted(turns, key=lambda t: (t.start_s, t.end_s))
    merged: list[SpeakerTurn] = [ordered[0]]
    for t in ordered[1:]:
        prev = merged[-1]
        if t.speaker == prev.speaker and t.start_s <= prev.end_s + gap_tol_s:
            merged[-1] = SpeakerTurn(
                start_s=prev.start_s,
                end_s=round(max(prev.end_s, t.end_s), 3),
                speaker=prev.speaker,
            )
        else:
            merged.append(t)
    return merged


def _diarize_mfcc_clustering(
    audio: np.ndarray,
    sr: int,
    *,
    num_speakers: int | None = None,
    distance_threshold: float = 0.25,
) -> list[SpeakerTurn]:
    """Speaker clustering using MFCC mean+std embeddings and cosine AgglomerativeClustering."""
    windows = _vad_active_windows(audio, sr)
    if not windows:
        return []
    if len(windows) == 1:
        s, e, _ = windows[0]
        return [SpeakerTurn(start_s=round(s, 3), end_s=round(e, 3), speaker="SPEAKER_00")]

    embeddings: list[np.ndarray] = []
    for _, _, seg in windows:
        mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=20)
        feat = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
        norm = float(np.linalg.norm(feat)) + 1e-8
        embeddings.append(feat / norm)
    emb_mat = np.vstack(embeddings)

    if num_speakers is not None and num_speakers >= 1:
        n_clusters = min(num_speakers, len(windows))
        if n_clusters == 1:
            labels = np.zeros(len(windows), dtype=int)
        else:
            labels = AgglomerativeClustering(
                n_clusters=n_clusters, metric="cosine", linkage="average"
            ).fit_predict(emb_mat)
    else:
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage="average",
        ).fit_predict(emb_mat)

    raw_turns = [
        SpeakerTurn(
            start_s=round(s, 3),
            end_s=round(e, 3),
            speaker=f"SPEAKER_{int(lbl):02d}",
        )
        for (s, e, _), lbl in zip(windows, labels, strict=True)
    ]
    return _merge_adjacent_turns(raw_turns)


def _diarize_energy_fallback(audio: np.ndarray, sr: int) -> list[SpeakerTurn]:
    """Pure energy-VAD fallback assigning a single speaker label."""
    windows = _vad_active_windows(audio, sr)
    raw = [
        SpeakerTurn(start_s=round(s, 3), end_s=round(e, 3), speaker="SPEAKER_00")
        for s, e, _ in windows
    ]
    return _merge_adjacent_turns(raw)


def diarize_audio(
    audio_path: str | Path,
    *,
    backend: DiarizeBackend = "pyannote",
    num_speakers: int | None = None,
    hf_token: str | None = None,
    sr: int = 16000,
) -> list[SpeakerTurn]:
    """Run speaker diarisation on ``audio_path`` with automatic fallback."""
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    if backend == "pyannote":
        token = hf_token or Secrets().hf_token
        if token:
            try:
                from pyannote.audio import Pipeline

                pipe = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=token,
                )
                diarization = pipe(str(src), num_speakers=num_speakers)
                turns = [
                    SpeakerTurn(
                        start_s=round(float(turn.start), 3),
                        end_s=round(float(turn.end), 3),
                        speaker=str(speaker),
                    )
                    for turn, _, speaker in diarization.itertracks(yield_label=True)
                ]
                return _merge_adjacent_turns(turns)
            except Exception as exc:
                log.warning("pyannote diarisation failed (%s); falling back to clustering", exc)
        else:
            log.info("HF_TOKEN not set; using speaker-embedding clustering fallback")

    audio, actual_sr = load_audio(src, sr=sr, mono=True)
    if audio.size == 0:
        return []

    if backend == "energy_fallback":
        turns = _diarize_energy_fallback(audio, actual_sr)
    else:
        turns = _diarize_mfcc_clustering(audio, actual_sr, num_speakers=num_speakers)

    log.info("Diarised %d turn(s) in %s (requested_backend=%s)", len(turns), src.name, backend)
    return turns


def merge_speakers_into_transcript(
    segments: list[TranscriptSegment],
    turns: list[SpeakerTurn],
) -> list[TranscriptSegment]:
    """Assign each transcript segment the speaker with maximum temporal overlap."""
    if not segments:
        return []
    if not turns:
        return [s.model_copy(update={"speaker": s.speaker or "SPEAKER_00"}) for s in segments]

    merged: list[TranscriptSegment] = []
    for seg in segments:
        best_speaker = "SPEAKER_00"
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg.end_s, turn.end_s) - max(seg.start_s, turn.start_s)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn.speaker

        if best_overlap <= 0.0:
            # Nearest turn midpoint fallback for tiny boundary offsets
            mid = (seg.start_s + seg.end_s) / 2.0
            nearest = min(turns, key=lambda t: abs(((t.start_s + t.end_s) / 2.0) - mid))
            best_speaker = nearest.speaker

        merged.append(seg.model_copy(update={"speaker": best_speaker}))
    return merged


def compute_der(
    ref_turns: list[SpeakerTurn],
    hyp_turns: list[SpeakerTurn],
    *,
    frame_step_s: float = 0.01,
) -> float:
    """Compute frame-discretised Diarization Error Rate with optimal speaker mapping."""
    if not ref_turns:
        return 0.0
    max_t = max(
        max((t.end_s for t in ref_turns), default=0.0),
        max((t.end_s for t in hyp_turns), default=0.0),
    )
    n_frames = max(1, int(np.ceil(max_t / frame_step_s)))
    ref_speakers = sorted({t.speaker for t in ref_turns})
    hyp_speakers = sorted({t.speaker for t in hyp_turns})
    ref_idx = {s: i for i, s in enumerate(ref_speakers)}
    hyp_idx = {s: j for j, s in enumerate(hyp_speakers)}

    ref_grid = np.full(n_frames, -1, dtype=int)
    hyp_grid = np.full(n_frames, -1, dtype=int)
    for t in ref_turns:
        s0, s1 = int(t.start_s / frame_step_s), min(n_frames, int(np.ceil(t.end_s / frame_step_s)))
        ref_grid[s0:s1] = ref_idx[t.speaker]
    for t in hyp_turns:
        s0, s1 = int(t.start_s / frame_step_s), min(n_frames, int(np.ceil(t.end_s / frame_step_s)))
        hyp_grid[s0:s1] = hyp_idx[t.speaker]

    overlap = np.zeros((len(ref_speakers), len(hyp_speakers)), dtype=int)
    both = (ref_grid >= 0) & (hyp_grid >= 0)
    for r_i, h_j in zip(ref_grid[both].tolist(), hyp_grid[both].tolist(), strict=True):
        overlap[r_i, h_j] += 1

    mapping: dict[int, int] = {}
    if overlap.size > 0:
        r_ind, c_ind = linear_sum_assignment(-overlap)
        mapping = {int(c): int(r) for r, c in zip(r_ind, c_ind, strict=True)}

    total_ref_speech = int(np.sum(ref_grid >= 0))
    if total_ref_speech == 0:
        return 0.0

    errors = 0
    for r_val, h_val in zip(ref_grid.tolist(), hyp_grid.tolist(), strict=True):
        if r_val < 0 and h_val >= 0:
            errors += 1  # false alarm
        elif r_val >= 0 and h_val < 0:
            errors += 1  # missed speech
        elif r_val >= 0 and h_val >= 0 and mapping.get(h_val, -99) != r_val:
            errors += 1  # speaker confusion
    return round(errors / float(total_ref_speech), 4)
