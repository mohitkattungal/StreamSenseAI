"""Per-shot VLM scene description combining keyframe visuals and ASR transcript spans.

Why this design:
    * Sending only raw frames misses dialogue/commentary context (e.g. a cricketer's
      name or a wicket call), while sending only ASR misses visual setting and actions.
    * Each shot combines its keyframe(s) with sanitized overlapping ASR text through
      :class:`VLMClient`, with a deterministic OpenCV+keyword fallback when no API keys
      are configured.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from streamsense.schemas import Shot, ShotDescription, TranscriptSegment
from streamsense.vlm.adapter import VLMClient
from streamsense.vlm.prompts import build_shot_describe_prompt

log = logging.getLogger(__name__)

_EVENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wicket", ("wicket", "bowled", "out", "lbw", "stumps", "caught")),
    ("goal", ("goal", "scored", "net", "penalty", "striker")),
    ("celebration", ("celebrat", "cheer", "trophy", "victory", "applause", "six")),
    ("interview", ("interview", "welcome", "guest", "question", "tell us")),
    ("chase", ("chase", "running", "pursuit", "escape", "sprint")),
    ("dialogue", ("said", "hello", "talk", "explain", "discuss")),
)


def _overlapping_transcript(
    shot: Shot,
    transcript: Sequence[TranscriptSegment],
) -> str:
    parts = [
        seg.text.strip()
        for seg in transcript
        if min(shot.end_s, seg.end_s) > max(shot.start_s, seg.start_s) and seg.text.strip()
    ]
    return " ".join(parts)


def heuristic_describe_shot(shot: Shot, transcript_text: str) -> ShotDescription:
    """Deterministic local fallback producing a grounded :class:`ShotDescription`."""
    low = transcript_text.lower()
    detected_event = "none"
    for ev, kws in _EVENT_KEYWORDS:
        if any(kw in low for kw in kws):
            detected_event = ev
            break

    setting = "unknown"
    objects: list[str] = []
    mean_b, mean_g, mean_r = 0.0, 0.0, 0.0
    if shot.keyframe_path and Path(shot.keyframe_path).exists():
        img = cv2.imread(shot.keyframe_path)
        if img is not None:
            mean_b, mean_g, mean_r = (float(x) for x in np.mean(img, axis=(0, 1)))
            if mean_g > mean_r * 1.15 and mean_g > mean_b * 1.15:
                setting = "stadium"
                objects.append("turf_field")
            elif mean_b > 130 and mean_r < 110:
                setting = "studio"
                objects.append("broadcast_graphics")
            else:
                setting = "outdoor" if np.mean(img) > 105 else "indoor"

    if "cricket" in low or "wicket" in low or "six" in low:
        setting = "stadium"
        objects.extend(["players", "pitch"])
    elif "studio" in low or "news" in low:
        setting = "studio"

    mood = "exciting" if detected_event in {"goal", "wicket", "celebration", "chase"} else "neutral"
    if not transcript_text and detected_event == "none":
        mood = "calm"

    importance = 0.8 if detected_event in {"goal", "wicket", "celebration", "chase"} else 0.45
    desc_parts = [
        f"Shot {shot.shot_id} ({shot.start_s:.1f}s-{shot.end_s:.1f}s) in {setting} setting"
    ]
    if transcript_text:
        snippet = transcript_text[:120].strip()
        desc_parts.append(f'with spoken context: "{snippet}"')
    if detected_event != "none":
        desc_parts.append(f"depicting {detected_event}")

    return ShotDescription(
        shot_id=shot.shot_id,
        description=", ".join(desc_parts) + ".",
        setting=setting,
        objects=sorted(set(objects)),
        people_count=1 if transcript_text else 0,
        actions=[detected_event] if detected_event != "none" else [],
        mood=mood,
        event=detected_event,
        importance=importance,
        safety_flags=["none"],
        confidence=0.65,
    )


def describe_shots(
    shots: Sequence[Shot],
    *,
    transcript: Sequence[TranscriptSegment] = (),
    client: VLMClient | None = None,
    allow_fallback: bool = True,
) -> list[ShotDescription]:
    """Describe each shot using :class:`VLMClient` (keyframe + overlapping ASR text)."""
    vlm = client or VLMClient()
    descriptions: list[ShotDescription] = []

    for shot in shots:
        tx = _overlapping_transcript(shot, transcript)
        prompt = build_shot_describe_prompt(shot.shot_id, shot.start_s, shot.end_s, tx)
        imgs = (
            [shot.keyframe_path]
            if (shot.keyframe_path and Path(shot.keyframe_path).exists())
            else ()
        )

        fallback_fn = (
            (lambda s=shot, t=tx: heuristic_describe_shot(s, t)) if allow_fallback else None
        )
        desc = vlm.complete_json(
            prompt,
            ShotDescription,
            images=imgs,
            fallback_fn=fallback_fn,
        )
        if desc.shot_id != shot.shot_id:
            desc = desc.model_copy(update={"shot_id": shot.shot_id})
        descriptions.append(desc)

    log.info(
        "Described %d shot(s) (cache_hit_rate=%.2f)", len(descriptions), vlm.stats.cache_hit_rate
    )
    return descriptions


def save_shot_descriptions(descriptions: Sequence[ShotDescription], out_path: str | Path) -> Path:
    """Write shot descriptions to JSON."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps([d.model_dump() for d in descriptions], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return dst
