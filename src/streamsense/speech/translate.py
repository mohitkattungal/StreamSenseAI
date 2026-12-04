"""Segment-aligned multilingual translation and OTT subtitle export.

Why this design:
    * Video dubbing and timed subtitles require 1-to-1 alignment between source and
      translated segments; free-form paragraph translation breaks timestamps.
    * When an LLM callback (Gemini/Groq) is provided, we enforce strict JSON-in /
      JSON-out length equality with automatic retries. When offline or without API keys,
      we fall back to ``deep-translator`` (free Google Translate wrapper) or identity
      pass-through so local runs never hard-fail.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

from streamsense.config import load_languages
from streamsense.io.subtitles import write_subtitles
from streamsense.schemas import SubtitleCue, TranscriptSegment

log = logging.getLogger(__name__)

LLMTranslateFn = Callable[[str], str]


class TranslationAlignmentError(RuntimeError):
    """Raised when an LLM translator fails to preserve segment count after retries."""


def _parse_aligned_json(raw_text: str, expected_count: int) -> list[str]:
    """Extract and validate a JSON list of ``expected_count`` translated strings."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = "\n".join(
            line for line in cleaned.splitlines() if not line.strip().startswith("```")
        ).strip()
    data = json.loads(cleaned)
    if isinstance(data, dict) and "translations" in data:
        data = data["translations"]
    if not isinstance(data, list) or len(data) != expected_count:
        raise ValueError(
            f"Expected list of {expected_count} translations, got {type(data).__name__}"
        )
    out: list[str] = []
    for item in data:
        if isinstance(item, dict) and "text" in item:
            out.append(str(item["text"]).strip())
        else:
            out.append(str(item).strip())
    return out


def _translate_via_llm(
    texts: list[str],
    target_lang_name: str,
    llm_fn: LLMTranslateFn,
    *,
    max_retries: int = 2,
) -> list[str]:
    payload = json.dumps([{"id": i, "text": t} for i, t in enumerate(texts)], ensure_ascii=False)
    prompt = (
        f"Translate each item's 'text' into natural {target_lang_name} suitable for OTT subtitles. "
        "Preserve the exact item count and order. Return ONLY a JSON array of objects "
        '[{"id": 0, "text": "..."}, ...] with no commentary.\n\n'
        f"INPUT:\n{payload}"
    )
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = llm_fn(prompt)
            return _parse_aligned_json(raw, len(texts))
        except Exception as exc:
            last_err = exc
            log.warning("LLM translation alignment retry %d/%d: %s", attempt + 1, max_retries, exc)
    raise TranslationAlignmentError(f"Translation alignment failed after retries: {last_err}")


_MYMEMORY_LOCALES: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "mr": "mr-IN",
}


def _translate_via_deep_translator(
    texts: list[str],
    source_lang: str,
    target_lang: str,
) -> list[str]:
    from deep_translator import GoogleTranslator, MyMemoryTranslator

    src_mm = _MYMEMORY_LOCALES.get(source_lang, source_lang)
    tgt_mm = _MYMEMORY_LOCALES.get(target_lang, target_lang)

    google_tl = GoogleTranslator(source=source_lang, target=target_lang)
    mm_tl: MyMemoryTranslator | None = None

    translated: list[str] = []
    for txt in texts:
        if not txt.strip():
            translated.append(txt)
            continue
        res: str | None = None
        if mm_tl is None:
            try:
                res = google_tl.translate(txt)
            except Exception:
                mm_tl = MyMemoryTranslator(source=src_mm, target=tgt_mm)
        if mm_tl is not None:
            res = mm_tl.translate(txt)
        translated.append(str(res).strip() if res else txt)
    return translated


def translate_segments(
    segments: list[TranscriptSegment],
    target_lang: str,
    *,
    source_lang: str | None = None,
    llm_fn: LLMTranslateFn | None = None,
) -> list[TranscriptSegment]:
    """Translate ``segments`` to ``target_lang`` while preserving exact count and timings."""
    if not segments:
        return []
    langs = load_languages()
    if target_lang not in langs:
        raise ValueError(f"Unsupported language {target_lang!r}; known={list(langs)}")

    inferred_src = source_lang or segments[0].lang or "auto"
    if inferred_src == target_lang:
        return [s.model_copy(update={"lang": target_lang}) for s in segments]

    texts = [s.text for s in segments]
    target_name = langs[target_lang]["name"]
    translated_texts: list[str] | None = None

    if llm_fn is not None:
        translated_texts = _translate_via_llm(texts, target_name, llm_fn)
    else:
        try:
            translated_texts = _translate_via_deep_translator(texts, inferred_src, target_lang)
        except Exception as exc:
            log.warning(
                "Offline/fallback translation failed (%s); keeping source text for %s",
                exc,
                target_lang,
            )
            translated_texts = texts

    return [
        seg.model_copy(update={"text": tr_text or seg.text, "lang": target_lang, "words": []})
        for seg, tr_text in zip(segments, translated_texts, strict=True)
    ]


def segments_to_subtitle_files(
    segments: list[TranscriptSegment],
    out_dir: str | Path,
    *,
    stem: str = "subtitles",
    include_speaker: bool = False,
) -> tuple[Path, Path]:
    """Write OTT-compliant ``.srt`` and ``.vtt`` files for ``segments``."""
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    cues: list[SubtitleCue] = []
    for idx, seg in enumerate(segments, start=1):
        txt = f"[{seg.speaker}] {seg.text}" if (include_speaker and seg.speaker) else seg.text
        cues.append(SubtitleCue(index=idx, start_s=seg.start_s, end_s=seg.end_s, text=txt))

    srt_path = write_subtitles(cues, dst_dir / f"{stem}.srt", apply_ott_rules=True)
    vtt_path = write_subtitles(cues, dst_dir / f"{stem}.vtt", apply_ott_rules=True)
    return srt_path, vtt_path
