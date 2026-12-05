"""Human-in-the-loop review queue generation, persistence, and cue validation helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from streamsense.io.subtitles import (
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_LINES,
    read_subtitles,
    write_subtitles,
)
from streamsense.schemas import (
    JobPreviewResponse,
    PipelineManifest,
    ReviewActionRequest,
    ReviewItem,
)

LANG_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}


def _inspect_subtitle_cues(manifest: PipelineManifest) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    for lang, sub_path_str in manifest.subtitles.items():
        path = Path(sub_path_str)
        if not path.exists():
            continue
        try:
            cues = read_subtitles(path)
        except Exception:
            continue

        lang_label = LANG_NAMES.get(lang, lang.upper())
        flagged_for_lang = 0
        for cue in cues:
            lines = cue.text.splitlines() or [cue.text]
            max_line = max((len(line) for line in lines), default=0)
            dur = max(0.1, cue.duration_s)
            cps = len(cue.text.replace("\n", "")) / dur
            reasons: list[str] = []
            if max_line > MAX_CHARS_PER_LINE:
                reasons.append(f"One line has {max_line} chars (limit is {MAX_CHARS_PER_LINE}).")
            if len(lines) > MAX_LINES:
                reasons.append(f"Uses {len(lines)} lines instead of at most {MAX_LINES}.")
            if cps > MAX_CPS:
                reasons.append(f"Reading speed is {cps:.1f} chars/s (limit is {MAX_CPS:.0f}).")

            if not reasons:
                continue

            items.append(
                ReviewItem(
                    item_id=f"{manifest.job_id}:cue:{lang}:{cue.index}",
                    job_id=manifest.job_id,
                    video_id=manifest.video_id,
                    video_title=manifest.video_id,
                    tool="sub",
                    kind="cue",
                    team="sub",
                    subtitle_label=f"{lang_label} subtitles · cue {cue.index}",
                    lang=lang,
                    cue_index=cue.index,
                    timestamp_s=cue.start_s,
                    duration_s=dur,
                    text=cue.text,
                    reason=" ".join(reasons),
                )
            )
            flagged_for_lang += 1
            if flagged_for_lang >= 4:
                break

    # Also surface low-confidence ASR transcript lines if no rule violations were flagged.
    if not items and manifest.transcript and manifest.subtitles:
        primary_lang = "en" if "en" in manifest.subtitles else next(iter(manifest.subtitles))
        for idx, seg in enumerate(manifest.transcript, start=1):
            if seg.avg_logprob is not None and seg.avg_logprob < -0.55:
                items.append(
                    ReviewItem(
                        item_id=f"{manifest.job_id}:asr:{primary_lang}:{idx}",
                        job_id=manifest.job_id,
                        video_id=manifest.video_id,
                        video_title=manifest.video_id,
                        tool="sub",
                        kind="cue",
                        team="sub",
                        subtitle_label=(
                            f"{LANG_NAMES.get(primary_lang, primary_lang)} subtitles · line {idx}"
                        ),
                        lang=primary_lang,
                        cue_index=idx,
                        timestamp_s=seg.start_s,
                        duration_s=max(0.5, seg.end_s - seg.start_s),
                        text=seg.text,
                        reason=(
                            "Speech recognition confidence was lower here. "
                            "Listen once to confirm."
                        ),
                    )
                )
                if len(items) >= 3:
                    break
    return items


def build_review_items(manifest: PipelineManifest) -> list[ReviewItem]:
    """Extract real human-review items from a completed pipeline manifest."""
    items: list[ReviewItem] = []
    if manifest.subtitles:
        items.extend(_inspect_subtitle_cues(manifest))

    for lang, dub_path in manifest.dubbed_videos.items():
        if not Path(dub_path).exists():
            continue
        lang_label = LANG_NAMES.get(lang, lang.upper())
        for idx, seg in enumerate(manifest.transcript, start=1):
            dur = max(0.25, seg.end_s - seg.start_s)
            cps = len(seg.text) / dur
            if cps > 16.0 or len(seg.text) > 70:
                items.append(
                    ReviewItem(
                        item_id=f"{manifest.job_id}:dub:{lang}:{idx}",
                        job_id=manifest.job_id,
                        video_id=manifest.video_id,
                        video_title=manifest.video_id,
                        tool="dub",
                        kind="dub",
                        team="loc",
                        subtitle_label=f"{lang_label} dub · line {idx}",
                        lang=lang,
                        cue_index=idx,
                        timestamp_s=seg.start_s,
                        duration_s=dur,
                        text=seg.text,
                        reason=(
                            f"Spoken slot is {dur:.1f}s ({cps:.1f} chars/s); voice may sound "
                            "hurried unless shortened slightly."
                        ),
                    )
                )
                if len([x for x in items if x.kind == "dub"]) >= 2:
                    break

    if manifest.tags is not None and manifest.tags.content_advisory:
        for adv in [a for a in manifest.tags.content_advisory if a.lower() != "none"][:2]:
            items.append(
                ReviewItem(
                    item_id=f"{manifest.job_id}:tag:{adv}",
                    job_id=manifest.job_id,
                    video_id=manifest.video_id,
                    video_title=manifest.video_id,
                    tool="tags",
                    kind="tag",
                    team="arc",
                    subtitle_label=f'Tag check · "{adv}"',
                    timestamp_s=manifest.shots[0].start_s if manifest.shots else 0.0,
                    text=adv,
                    tag_name=adv,
                    reason="Content advisory or inferred label flagged for editorial confirmation.",
                )
            )

    for dup in manifest.duplicate_matches:
        if dup.is_duplicate or dup.combined_score >= 0.45:
            items.append(
                ReviewItem(
                    item_id=f"{manifest.job_id}:dup:{dup.candidate_video_id}",
                    job_id=manifest.job_id,
                    video_id=manifest.video_id,
                    video_title=manifest.video_id,
                    tool="check",
                    kind="dup",
                    team="arc",
                    subtitle_label="Possible duplicate",
                    candidate_video_id=dup.candidate_video_id,
                    similarity_score=dup.combined_score,
                    reason=(
                        f"Audio/visual match ({round(dup.combined_score * 100)}%) against "
                        f"library item {dup.candidate_video_id}."
                    ),
                )
            )
            break

    return items


def apply_review_action(
    manifest: PipelineManifest,
    item_id: str,
    body: ReviewActionRequest,
) -> tuple[PipelineManifest, ReviewItem]:
    """Apply an employee review decision, persisting subtitle or tag updates to disk."""
    target_idx = next(
        (i for i, item in enumerate(manifest.review_items) if item.item_id == item_id),
        None,
    )
    if target_idx is None:
        raise KeyError(f"Review item {item_id!r} not found")

    item = manifest.review_items[target_idx]
    updated_item = item

    if (
        body.edited_text is not None
        and item.kind in {"cue", "dub"}
        and item.lang in manifest.subtitles
        and item.cue_index is not None
    ):
        srt_path = Path(manifest.subtitles[item.lang])
        if srt_path.exists():
            cues = read_subtitles(srt_path)
            new_cues = []
            for cue in cues:
                if cue.index == item.cue_index:
                    new_cues.append(cue.model_copy(update={"text": body.edited_text}))
                else:
                    new_cues.append(cue)
            write_subtitles(new_cues, srt_path, apply_ott_rules=False)
            vtt_path = srt_path.with_suffix(".vtt")
            if vtt_path.exists():
                write_subtitles(new_cues, vtt_path, apply_ott_rules=False)
        updated_item = updated_item.model_copy(update={"text": body.edited_text})

    if body.action == "redo" and item.kind in {"cue", "dub"} and body.edited_text is None:
        # Attempt one AI/heuristic shortening pass before saving back to pending/redo.
        compact = " ".join(item.text.split())
        if len(compact) > MAX_CHARS_PER_LINE * 2:
            compact = compact[: MAX_CHARS_PER_LINE * 2 - 1].rstrip() + "…"
        words = compact.split()
        mid = len(words) // 2
        if len(compact) > MAX_CHARS_PER_LINE and mid > 0:
            compact = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
        updated_item = updated_item.model_copy(update={"text": compact, "status": "redo"})
    elif body.action in {"approve", "keep_both"}:
        updated_item = updated_item.model_copy(update={"status": "approved"})
    elif body.action in {"remove", "duplicate"}:
        updated_item = updated_item.model_copy(update={"status": "removed"})
        if item.kind == "tag" and item.tag_name and manifest.tags is not None:
            new_tags = manifest.tags.model_copy(
                update={
                    "genres": [g for g in manifest.tags.genres if g != item.tag_name],
                    "themes": [t for t in manifest.tags.themes if t != item.tag_name],
                    "moods": [m for m in manifest.tags.moods if m != item.tag_name],
                    "content_advisory": [
                        a for a in manifest.tags.content_advisory if a != item.tag_name
                    ],
                }
            )
            manifest = manifest.model_copy(update={"tags": new_tags})
            if manifest.tags_csv_path and Path(manifest.tags_csv_path).exists():
                _write_tags_csv(Path(manifest.tags_csv_path), manifest)
    elif body.action == "skip":
        reordered = [it for i, it in enumerate(manifest.review_items) if i != target_idx] + [
            updated_item
        ]
        manifest = manifest.model_copy(update={"review_items": reordered})
        return manifest, updated_item

    new_items = list(manifest.review_items)
    new_items[target_idx] = updated_item
    manifest = manifest.model_copy(update={"review_items": new_items})
    return manifest, updated_item


def _write_tags_csv(path: Path, manifest: PipelineManifest) -> None:
    if manifest.tags is None:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["category", "value"])
        for g in manifest.tags.genres:
            writer.writerow(["genre", g])
        for t in manifest.tags.themes:
            writer.writerow(["theme", t])
        for m in manifest.tags.moods:
            writer.writerow(["mood", m])
        for lang in manifest.tags.languages:
            writer.writerow(["language", lang])
        for adv in manifest.tags.content_advisory:
            if adv.lower() != "none":
                writer.writerow(["advisory", adv])


def write_live_preview(
    output_dir: Path,
    preview: JobPreviewResponse,
) -> Path:
    """Persist intermediate job preview JSON so running jobs can stream live visuals."""
    dst = output_dir / "preview.json"
    dst.write_text(preview.model_dump_json(indent=2), encoding="utf-8")
    return dst


def build_preview_from_manifest(manifest: PipelineManifest) -> JobPreviewResponse:
    """Create a :class:`JobPreviewResponse` from a completed manifest."""
    sub_preview: dict[str, list[dict[str, Any]]] = {}
    for lang, p_str in manifest.subtitles.items():
        p = Path(p_str)
        if p.exists():
            try:
                cues = read_subtitles(p)[:8]
                sub_preview[lang] = [
                    {"start_s": c.start_s, "end_s": c.end_s, "text": c.text} for c in cues
                ]
            except Exception:
                continue

    shot_scores = (
        [
            {
                "shot_id": sc.shot_id,
                "start_s": sc.start_s,
                "end_s": sc.end_s,
                "total_score": sc.total_score,
                "selected": sc.selected,
            }
            for sc in manifest.highlights.scores
        ]
        if manifest.highlights
        else []
    )
    selected_ids = manifest.highlights.selected_shot_ids if manifest.highlights else []
    chapters = (
        [
            {"start_s": sc.start_s, "end_s": sc.end_s, "title": sc.title}
            for sc in manifest.summary.scenes
        ]
        if manifest.summary
        else []
    )
    tags: list[dict[str, Any]] = []
    if manifest.tags:
        for g in manifest.tags.genres:
            tags.append({"label": g, "category": "genre", "uncertain": False})
        for t in manifest.tags.themes:
            tags.append({"label": t, "category": "theme", "uncertain": False})
        for a in manifest.tags.content_advisory:
            if a.lower() != "none":
                tags.append({"label": a, "category": "advisory", "uncertain": True})

    src_size = Path(manifest.input_path).stat().st_size if Path(manifest.input_path).exists() else 0
    proxy_p = Path(manifest.output_dir) / "interim" / "proxy_480p.mp4"
    proxy_size = proxy_p.stat().st_size if proxy_p.exists() else src_size

    return JobPreviewResponse(
        job_id=manifest.job_id,
        video_id=manifest.video_id,
        duration_s=manifest.media_info.duration_s if manifest.media_info else 0.0,
        width=manifest.media_info.width if manifest.media_info else None,
        height=manifest.media_info.height if manifest.media_info else None,
        input_size_bytes=src_size,
        proxy_size_bytes=proxy_size,
        shots=manifest.shots,
        transcript=manifest.transcript[:12],
        subtitles_preview=sub_preview,
        shot_scores=shot_scores,
        selected_shot_ids=selected_ids,
        descriptions=manifest.descriptions if hasattr(manifest, "descriptions") else [],
        chapters=chapters,
        tags=tags,
    )
