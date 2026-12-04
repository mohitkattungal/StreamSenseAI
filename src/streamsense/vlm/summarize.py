"""Scene grouping (visual similarity + boundary check), chapters, synopsis, and grounding audit.

Why this design:
    * Shots are low-level camera cuts (every 2-6 s); OTT users navigate by **scenes**
      and **chapters** (30-120 s thematic blocks).
    * Grouping adjacent shots via cosine similarity of visual embeddings (OpenCLIP when
      injected, or spatial HSV histogram fallback) merges continuous camera angles before
      generating summaries, chapters, and bilingual EN/HI recaps.
    * A separate verification pass checks whether generated scene claims are supported by
      cited shot evidence and logs the disagreement rate to mitigate hallucinations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field

from streamsense.schemas import (
    ChapterItem,
    SceneSummary,
    Shot,
    ShotDescription,
    TranscriptSegment,
    VideoSummaryResult,
)
from streamsense.vlm.adapter import VLMClient
from streamsense.vlm.prompts import build_grounding_verify_prompt, build_scene_summary_prompt

log = logging.getLogger(__name__)

EmbedFn = Callable[[Path], np.ndarray]


class _LLMSceneItem(BaseModel):
    scene_id: int = 0
    title: str
    summary: str
    key_events: list[str] = Field(default_factory=list)
    evidence_shot_ids: list[int] = Field(default_factory=list)


class _LLMSummaryPayload(BaseModel):
    scenes: list[_LLMSceneItem]
    synopsis_en: str
    recap_en: str
    recap_hi: str


class _GroundingCheck(BaseModel):
    supported: bool
    reason: str = ""


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}" if hours else f"{mins:02d}:{secs:02d}"


def _visual_hist_embedding(image_path: Path) -> np.ndarray:
    """Fallback normalised HSV histogram vector when CLIP embeddings are not supplied."""
    img = cv2.imread(str(image_path))
    if img is None:
        return np.zeros(64, dtype=np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 1e-8 else hist


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def group_shots_into_scenes(
    shots: Sequence[Shot],
    descriptions: Sequence[ShotDescription],
    *,
    sim_threshold: float = 0.78,
    max_scene_shots: int = 6,
    embed_fn: EmbedFn | None = None,
) -> list[list[int]]:
    """Cluster contiguous shots into scenes using visual cosine similarity + setting continuity."""
    if not shots:
        return []
    desc_map = {d.shot_id: d for d in descriptions}
    vec_fn = embed_fn or _visual_hist_embedding

    embs: list[np.ndarray | None] = []
    for s in shots:
        if s.keyframe_path and Path(s.keyframe_path).exists():
            embs.append(vec_fn(Path(s.keyframe_path)))
        else:
            embs.append(None)

    groups: list[list[int]] = [[0]]
    for i in range(1, len(shots)):
        prev_idx = groups[-1][-1]
        prev_s = shots[prev_idx]
        curr_s = shots[i]
        prev_d = desc_map.get(prev_s.shot_id)
        curr_d = desc_map.get(curr_s.shot_id)

        same_setting = (
            prev_d is not None
            and curr_d is not None
            and prev_d.setting == curr_d.setting
            and curr_d.setting != "unknown"
        )
        e_prev, e_curr = embs[prev_idx], embs[i]
        sim = _cosine(e_prev, e_curr) if (e_prev is not None and e_curr is not None) else 0.8

        if len(groups[-1]) < max_scene_shots and (sim >= sim_threshold or same_setting):
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _heuristic_summary_payload(
    grouped_shots: list[list[int]],
    shots: Sequence[Shot],
    desc_map: dict[int, ShotDescription],
) -> _LLMSummaryPayload:
    scenes: list[_LLMSceneItem] = []
    for sc_id, idx_list in enumerate(grouped_shots):
        s_objs = [shots[i] for i in idx_list]
        s_ids = [s.shot_id for s in s_objs]
        descs = [desc_map[sid] for sid in s_ids if sid in desc_map]
        events = sorted({d.event for d in descs if d.event and d.event != "none"})
        settings = [d.setting for d in descs if d.setting != "unknown"]
        main_setting = settings[0] if settings else "video"
        title = (
            f"{main_setting.title()}: {', '.join(events)}"
            if events
            else f"Scene {sc_id + 1} ({main_setting.title()})"
        )
        summary_text = (
            " ".join(d.description for d in descs[:3])
            or f"Segment spanning {s_objs[0].start_s:.1f}s to {s_objs[-1].end_s:.1f}s."
        )
        scenes.append(
            _LLMSceneItem(
                scene_id=sc_id,
                title=title,
                summary=summary_text,
                key_events=events,
                evidence_shot_ids=s_ids,
            )
        )

    all_events = sorted({ev for sc in scenes for ev in sc.key_events})
    ev_phrase = ", ".join(all_events) if all_events else "multiple visual segments"
    total_s = shots[-1].end_s if shots else 0.0
    open_title = scenes[0].title if scenes else "the opening"
    end_title = scenes[-1].title if scenes else "the finale"
    synopsis_en = (
        f"This {total_s:.1f}-second video comprises {len(scenes)} scene(s) "
        f"across {len(shots)} shot(s). Key observed events include {ev_phrase}. "
        f"Highlights span {open_title} through {end_title}."
    )
    recap_en = f"Quick recap: {len(scenes)} scenes featuring {ev_phrase}."
    recap_hi = f"संक्षिप्त रीकैप: इस वीडियो में {len(scenes)} दृश्य हैं जिनमें {ev_phrase} प्रमुख हैं।"
    return _LLMSummaryPayload(
        scenes=scenes,
        synopsis_en=synopsis_en,
        recap_en=recap_en,
        recap_hi=recap_hi,
    )


def verify_grounding(
    scenes: Sequence[SceneSummary],
    desc_map: dict[int, ShotDescription],
    transcript: Sequence[TranscriptSegment],
    client: VLMClient,
    *,
    allow_fallback: bool = True,
) -> tuple[int, int, float]:
    """Verify each scene summary against its cited shot descriptions and transcript."""
    checks = 0
    disagreements = 0
    for sc in scenes:
        ev_texts = [desc_map[sid].description for sid in sc.evidence_shot_ids if sid in desc_map]
        for seg in transcript:
            if min(sc.end_s, seg.end_s) > max(sc.start_s, seg.start_s):
                ev_texts.append(seg.text)
        evidence_blob = " ".join(ev_texts)

        def _heuristic_verify(claim: str = sc.summary, ev: str = evidence_blob) -> _GroundingCheck:
            c_tokens = {w.strip(".,!?:;\"'").lower() for w in claim.split() if len(w) > 3}
            e_low = ev.lower()
            if not c_tokens:
                return _GroundingCheck(supported=True, reason="trivial claim")
            hits = sum(1 for tok in c_tokens if tok in e_low)
            ok = (hits / float(len(c_tokens))) >= 0.25 or not ev.strip()
            return _GroundingCheck(supported=ok, reason=f"token_overlap={hits}/{len(c_tokens)}")

        prompt = build_grounding_verify_prompt(sc.summary, evidence_blob)
        res = client.complete_json(
            prompt,
            _GroundingCheck,
            fallback_fn=_heuristic_verify if allow_fallback else None,
        )
        checks += 1
        if not res.supported:
            disagreements += 1

    rate = round(disagreements / float(checks), 4) if checks > 0 else 0.0
    return checks, disagreements, rate


def summarize_video(
    shots: Sequence[Shot],
    descriptions: Sequence[ShotDescription],
    *,
    transcript: Sequence[TranscriptSegment] = (),
    client: VLMClient | None = None,
    sim_threshold: float = 0.78,
    embed_fn: EmbedFn | None = None,
    allow_fallback: bool = True,
) -> VideoSummaryResult:
    """Merge shots into scenes, generate chapters/synopsis/EN+HI recaps, and verify grounding."""
    if not shots:
        return VideoSummaryResult(
            scenes=[],
            chapters=[],
            synopsis_en="No shots detected in video.",
            recap_en="Empty video.",
            recap_hi="कोई दृश्य उपलब्ध नहीं है।",
        )

    vlm = client or VLMClient()
    desc_map = {d.shot_id: d for d in descriptions}
    grouped = group_shots_into_scenes(
        shots, descriptions, sim_threshold=sim_threshold, embed_fn=embed_fn
    )

    scenes_input: list[dict[str, object]] = []
    for sc_id, idx_list in enumerate(grouped):
        s_objs = [shots[i] for i in idx_list]
        s_ids = [s.shot_id for s in s_objs]
        scenes_input.append(
            {
                "scene_id": sc_id,
                "shot_ids": s_ids,
                "start_s": s_objs[0].start_s,
                "end_s": s_objs[-1].end_s,
                "shots": [desc_map[sid].model_dump() for sid in s_ids if sid in desc_map],
            }
        )

    prompt = build_scene_summary_prompt(scenes_input)
    payload = vlm.complete_json(
        prompt,
        _LLMSummaryPayload,
        fallback_fn=(
            (lambda: _heuristic_summary_payload(grouped, shots, desc_map))
            if allow_fallback
            else None
        ),
    )

    valid_shot_ids = {s.shot_id for s in shots}
    scenes: list[SceneSummary] = []
    chapters: list[ChapterItem] = []
    for sc_id, idx_list in enumerate(grouped):
        s_objs = [shots[i] for i in idx_list]
        default_ids = [s.shot_id for s in s_objs]
        llm_sc = payload.scenes[sc_id] if sc_id < len(payload.scenes) else None

        ev_ids = [
            sid
            for sid in (llm_sc.evidence_shot_ids if llm_sc else default_ids)
            if sid in valid_shot_ids
        ]
        if not ev_ids:
            ev_ids = default_ids
        shot_lookup = {s.shot_id: s for s in shots}
        ev_ts = [
            f"{_fmt_mmss(shot_lookup[sid].start_s)}-{_fmt_mmss(shot_lookup[sid].end_s)}"
            for sid in ev_ids
        ]

        start_s = s_objs[0].start_s
        end_s = s_objs[-1].end_s
        title = llm_sc.title if llm_sc else f"Scene {sc_id + 1}"
        scenes.append(
            SceneSummary(
                scene_id=sc_id,
                shot_ids=default_ids,
                start_s=start_s,
                end_s=end_s,
                title=title,
                summary=llm_sc.summary if llm_sc else title,
                key_events=llm_sc.key_events if llm_sc else [],
                evidence_shot_ids=ev_ids,
                evidence_timestamps=ev_ts,
            )
        )
        chapters.append(
            ChapterItem(
                chapter_id=sc_id,
                start_s=start_s,
                end_s=end_s,
                timestamp=_fmt_mmss(start_s),
                title=title,
                evidence_shot_ids=ev_ids,
            )
        )

    checks, disagreements, rate = verify_grounding(
        scenes, desc_map, transcript, vlm, allow_fallback=allow_fallback
    )
    return VideoSummaryResult(
        scenes=scenes,
        chapters=chapters,
        synopsis_en=payload.synopsis_en,
        recap_en=payload.recap_en,
        recap_hi=payload.recap_hi,
        grounding_checks=checks,
        grounding_disagreements=disagreements,
        grounding_disagreement_rate=rate,
    )
