"""Multilingual Automatic Speech Recognition via ``faster-whisper`` (CTranslate2).

Why this design:
    * ``faster-whisper`` runs 4-bit/int8 quantized Whisper models on CPU ~3-4x faster
      than PyTorch Whisper with identical accuracy and lower RAM footprint.
    * Word-level timestamps + Silero VAD filtering prevent hallucinated text during
      long musical/silent OTT intros and allow accurate subtitle re-splitting and
      speaker-turn alignment.
    * ``normalize_transcript_text`` preserves Devanagari characters (``\\u0900-\\u097F``,
      Hindi/Marathi matras and conjuncts) while normalizing Unicode to NFC and removing
      punctuation for consistent WER/CER evaluation.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import torch

from streamsense.audio.extract import load_audio
from streamsense.config import REPO_ROOT, load_languages
from streamsense.schemas import TranscriptSegment, WordTimestamp

log = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _whisper_cache_dir() -> Path:
    cache_dir = REPO_ROOT / ".cache" / "huggingface" / "whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))
    return cache_dir


def normalize_transcript_text(text: str) -> str:
    """Canonical Unicode-NFC normaliser for English, Hindi, and Marathi WER/CER.

    Steps: Unicode NFC -> lowercase -> strip punctuation (preserving Devanagari
    combining marks in ``U+0900..U+097F``) -> collapse whitespace.
    """
    nfc = unicodedata.normalize("NFC", text).lower()
    no_punct = _PUNCT_RE.sub(" ", nfc)
    return _SPACE_RE.sub(" ", no_punct).strip()


def resolve_asr_device_and_compute(
    device: str = "auto",
    compute_type: str = "int8",
) -> tuple[str, str]:
    """Resolve ``device='auto'`` and compatible CTranslate2 compute type."""
    if device == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved = device
    if resolved == "cpu" and compute_type == "float16":
        return "cpu", "int8"
    return resolved, compute_type


@functools.lru_cache(maxsize=2)
def _get_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    """Load and cache a CTranslate2 ``WhisperModel`` in memory across utterances."""
    from faster_whisper import WhisperModel

    root = _whisper_cache_dir()
    try:
        return WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(root),
            local_files_only=True,
        )
    except Exception:
        return WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(root),
        )


def transcribe_audio(
    audio_path: str | Path,
    *,
    model_size: str = "small",
    language: str | None = None,
    compute_type: str = "int8",
    device: str = "auto",
    vad_filter: bool = True,
    beam_size: int = 5,
    word_timestamps: bool = True,
) -> list[TranscriptSegment]:
    """Transcribe ``audio_path`` with ``faster-whisper`` and return timed segments."""
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    if language is not None:
        langs = load_languages()
        whisper_lang = langs[language]["whisper"] if language in langs else language
    else:
        whisper_lang = None

    resolved_dev, resolved_ct = resolve_asr_device_and_compute(device, compute_type)
    model = _get_whisper_model(model_size, resolved_dev, resolved_ct)

    audio_arr, _ = load_audio(src, sr=16000, mono=True)
    raw_segments, info = model.transcribe(
        audio_arr,
        language=whisper_lang,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
        beam_size=beam_size,
    )
    detected_lang = str(getattr(info, "language", whisper_lang or "en"))

    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        words = [
            WordTimestamp(
                start_s=round(max(0.0, float(w.start)), 3),
                end_s=round(max(float(w.start), float(w.end)), 3),
                word=w.word.strip(),
                probability=round(min(1.0, max(0.0, float(w.probability))), 4),
            )
            for w in (seg.words or [])
            if w.word.strip()
        ]
        segments.append(
            TranscriptSegment(
                start_s=round(max(0.0, float(seg.start)), 3),
                end_s=round(max(float(seg.start), float(seg.end)), 3),
                text=text,
                lang=detected_lang,
                avg_logprob=round(float(seg.avg_logprob), 4),
                words=words,
            )
        )

    log.info(
        "Transcribed %d segment(s) from %s (model=%s, lang=%s, dev=%s)",
        len(segments),
        src.name,
        model_size,
        detected_lang,
        resolved_dev,
    )
    return segments


def save_transcript_json(segments: list[TranscriptSegment], out_path: str | Path) -> Path:
    """Persist transcript segments to JSON."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps([s.model_dump() for s in segments], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return dst


def load_transcript_json(path: str | Path) -> list[TranscriptSegment]:
    """Load and validate transcript segments from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [TranscriptSegment.model_validate(item) for item in raw]
