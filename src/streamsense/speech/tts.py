"""Text-to-Speech synthesis using free Microsoft ``edge-tts`` Indian & English neural voices.

Why this design:
    * ``edge-tts`` provides natural-sounding neural voices for Indian English
      (``en-IN-NeerjaNeural``), Hindi (``hi-IN-SwaraNeural``), and Marathi
      (``mr-IN-AarohiNeural``) free of charge and without GPU requirements.
    * Voice-cloning (``experimental_clone=True``, e.g. XTTS-v2) is gated behind an
      explicit flag with a consent & non-commercial licence notice; never enabled by default.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

import numpy as np

from streamsense.audio.extract import save_wav
from streamsense.config import load_languages
from streamsense.io.ffmpeg_ops import run_ffmpeg

log = logging.getLogger(__name__)


def resolve_tts_voice(lang: str, voice_override: str | None = None) -> str:
    """Resolve neural TTS voice name from ``configs/languages.yaml``."""
    if voice_override:
        return voice_override
    langs = load_languages()
    if lang not in langs:
        raise ValueError(f"Unsupported TTS language {lang!r}; known={list(langs)}")
    return langs[lang]["tts_voice"]


async def _synthesize_edge_tts_async(text: str, voice: str, out_mp3: Path, rate: str) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await comm.save(str(out_mp3))


def _run_coro_sync(coro: object) -> None:
    """Run an async coroutine safely even if called from inside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)  # type: ignore[arg-type]
        return
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()  # type: ignore[arg-type]


def synthesize_speech(
    text: str,
    out_wav: str | Path,
    *,
    lang: str = "hi",
    voice: str | None = None,
    sr: int = 48000,
    rate: str = "+0%",
    experimental_clone: bool = False,
) -> Path:
    """Synthesize ``text`` into a mono ``sr`` Hz PCM WAV file via ``edge-tts``."""
    if experimental_clone:
        raise NotImplementedError(
            "Experimental voice cloning (XTTS-v2) is disabled by default. Note: XTTS-v2 "
            "carries a non-commercial Coqui Public Model License, requires explicit speaker "
            "consent, and outputs must be watermarked."
        )

    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cleaned = text.strip()
    if not cleaned:
        save_wav(dst, np.zeros(int(0.5 * sr), dtype=np.float32), sr)
        return dst

    chosen_voice = resolve_tts_voice(lang, voice)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_mp3 = Path(tmp) / "tts.mp3"
        _run_coro_sync(_synthesize_edge_tts_async(cleaned, chosen_voice, tmp_mp3, rate))
        run_ffmpeg(["-i", str(tmp_mp3), "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])
    log.debug("Synthesized TTS (%s, voice=%s) -> %s", lang, chosen_voice, dst.name)
    return dst
