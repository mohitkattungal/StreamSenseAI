"""Multilingual TTS dubbing with Demucs background-stem ducking and multi-track muxing.

Why this design:
    * Replacing the entire audio track loses music, ambience, and sound effects.
      Instead, we mix the time-fitted TTS track over the separated ``background`` stem
      with smooth sidechain-style ducking (-10 dB when dubbed speech is active) and
      loudness-normalise to -23 LUFS.
    * Muxing keeps the original audio track at stream 0 and adds the dubbed track at
      stream 1 tagged with ISO 639-2 language metadata (e.g. ``hin``, ``mar``, ``eng``).

Ethics & consent note:
    * Synthetic dubbing uses neutral platform voices (``edge-tts``) by default. Any
      future voice-cloning extension must only process consented voices and watermark
      the generated track.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np

from streamsense.audio.enhance import normalize_lufs_array
from streamsense.audio.extract import load_audio, save_wav
from streamsense.config import load_languages
from streamsense.io.ffmpeg_ops import mux
from streamsense.schemas import DubbingResult, TranscriptSegment
from streamsense.speech.align import ShortenFn, SynthesizeFn, time_fit_segment_audio
from streamsense.speech.tts import synthesize_speech

log = logging.getLogger(__name__)


def mix_voice_over_background(
    voice_mono: np.ndarray,
    background: np.ndarray | None,
    sr: int,
    *,
    duck_db: float = -10.0,
    ramp_ms: float = 80.0,
) -> np.ndarray:
    """Mix mono ``voice_mono`` over stereo ``background`` with smooth sidechain ducking."""
    voice_stereo = np.stack([voice_mono, voice_mono], axis=0).astype(np.float32)
    if background is None or background.size == 0:
        return voice_stereo

    bg = background.astype(np.float32)
    if bg.ndim == 1:
        bg = np.stack([bg, bg], axis=0)
    elif bg.shape[0] == 1:
        bg = np.repeat(bg, 2, axis=0)
    else:
        bg = bg[:2]

    n = max(voice_stereo.shape[1], bg.shape[1])
    v_pad = np.zeros((2, n), dtype=np.float32)
    b_pad = np.zeros((2, n), dtype=np.float32)
    v_pad[:, : voice_stereo.shape[1]] = voice_stereo
    b_pad[:, : bg.shape[1]] = bg

    # Active speech mask smoothed with a box window so background gain ducks smoothly
    active = (np.abs(v_pad[0]) > 1e-3).astype(np.float32)
    win = max(1, int((ramp_ms / 1000.0) * sr))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    activity_env = np.clip(np.convolve(active, kernel, mode="same") * 3.0, 0.0, 1.0)
    duck_gain = 10.0 ** (duck_db / 20.0)
    gain_curve = 1.0 - activity_env * (1.0 - duck_gain)

    mixed = v_pad + b_pad * gain_curve[None, :]
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def build_dubbed_audio(
    segments: list[TranscriptSegment],
    out_wav: str | Path,
    *,
    target_lang: str = "hi",
    background_wav: str | Path | None = None,
    total_duration_s: float | None = None,
    sr: int = 48000,
    duck_db: float = -10.0,
    target_lufs: float = -23.0,
    voice_override: str | None = None,
    shorten_fn: ShortenFn | None = None,
    synthesize_fn: SynthesizeFn | None = None,
) -> tuple[Path, int]:
    """Synthesize, time-fit, duck-mix, and loudness-normalise a dubbed audio track."""
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    bg_arr: np.ndarray | None = None
    bg_dur_s = 0.0
    if background_wav is not None and Path(background_wav).exists():
        bg_arr, _ = load_audio(background_wav, sr=sr, mono=False)
        bg_dur_s = bg_arr.shape[-1] / float(sr)

    seg_end_s = max((s.end_s for s in segments), default=0.0)
    final_dur_s = max(total_duration_s or 0.0, bg_dur_s, seg_end_s, 1.0)
    timeline = np.zeros(int(round(final_dur_s * sr)), dtype=np.float32)

    synth: SynthesizeFn = synthesize_fn or (
        lambda txt, path: synthesize_speech(
            txt, path, lang=target_lang, voice=voice_override, sr=sr
        )
    )

    shortened_count = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, seg in enumerate(segments):
            dur = seg.end_s - seg.start_s
            if dur <= 0.05 or not seg.text.strip():
                continue
            seg_wav, was_short, _ = time_fit_segment_audio(
                seg.text,
                dur,
                tmp_dir / f"seg_{idx:04d}.wav",
                synthesize_fn=synth,
                shorten_fn=shorten_fn,
                sr=sr,
            )
            if was_short:
                shortened_count += 1
            clip, _ = load_audio(seg_wav, sr=sr, mono=True)
            s0 = int(round(seg.start_s * sr))
            s1 = min(len(timeline), s0 + len(clip))
            if s1 > s0:
                timeline[s0:s1] += clip[: s1 - s0]

    mixed = mix_voice_over_background(timeline, bg_arr, sr, duck_db=duck_db)
    normalized = normalize_lufs_array(mixed, sr, target_lufs=target_lufs)
    save_wav(dst, normalized, sr)
    log.info(
        "Built %s dubbed track -> %s (segments=%d, shortened=%d)",
        target_lang,
        dst.name,
        len(segments),
        shortened_count,
    )
    return dst, shortened_count


def dub_video(
    video_path: str | Path,
    segments: list[TranscriptSegment],
    out_dir: str | Path,
    *,
    target_lang: str = "hi",
    background_wav: str | Path | None = None,
    duck_db: float = -10.0,
    target_lufs: float = -23.0,
    voice_override: str | None = None,
    shorten_fn: ShortenFn | None = None,
    synthesize_fn: SynthesizeFn | None = None,
) -> DubbingResult:
    """Build a dubbed audio track and mux it as an additional language-tagged audio stream."""
    src = Path(video_path)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    langs = load_languages()
    if target_lang not in langs:
        raise ValueError(f"Unsupported language {target_lang!r}; known={list(langs)}")
    ffmpeg_lang = langs[target_lang]["ffmpeg_lang"]

    dub_wav = dst_dir / f"{src.stem}_dub_{target_lang}.wav"
    _, shortened_count = build_dubbed_audio(
        segments,
        dub_wav,
        target_lang=target_lang,
        background_wav=background_wav,
        duck_db=duck_db,
        target_lufs=target_lufs,
        voice_override=voice_override,
        shorten_fn=shorten_fn,
        synthesize_fn=synthesize_fn,
    )

    muxed_mp4 = dst_dir / f"{src.stem}_dubbed_{target_lang}.mp4"
    mux(
        src,
        dub_wav,
        muxed_mp4,
        audio_lang=ffmpeg_lang,
        keep_original_audio=True,
    )
    return DubbingResult(
        target_lang=target_lang,
        dubbed_audio_path=str(dub_wav),
        muxed_video_path=str(muxed_mp4),
        num_segments=len(segments),
        shortened_segments=shortened_count,
    )
