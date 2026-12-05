"""End-to-end StreamSense AI pipeline orchestrator with caching and partial failure recovery.

Why this design:
    * Orchestrates Modules 1-7 sequentially on a shared ``PipelineContext``, timing
      every stage and persisting ``manifest.json`` after completion.
    * Non-fatal stages (e.g. VLM or TTS network hiccups) record ``StageStatus.FAILED``
      with a diagnostic message while allowing downstream stages to run, producing
      ``JobStatus.PARTIAL`` instead of discarding already-computed artifacts.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.config import AppConfig, load_config
from streamsense.io.subtitles import read_subtitles
from streamsense.pipeline.cache import StageCache, compute_media_signature
from streamsense.pipeline.review import build_review_items, write_live_preview
from streamsense.pipeline.stages import (
    PipelineContext,
    run_audio_ai_stage,
    run_highlights_stage,
    run_ingest_stage,
    run_search_stage,
    run_shots_stage,
    run_speech_stage,
    run_transcode_stage,
    run_vision_stage,
    run_vlm_stage,
)
from streamsense.schemas import (
    JobPreviewResponse,
    JobStatus,
    PipelineManifest,
    PipelineOptions,
    StageRecord,
    StageStatus,
)
from streamsense.search.index import VectorStore

log = logging.getLogger(__name__)

StageCallback = Callable[[str, StageRecord], None]


def _execute_stage(
    name: str,
    fn: Callable[[PipelineContext], dict[str, Any]],
    ctx: PipelineContext,
    cache: StageCache | None,
    stages: dict[str, StageRecord],
    on_stage_update: StageCallback | None,
    *,
    enabled: bool = True,
    restore_from_cache: bool = False,
) -> bool:
    """Run one stage, update ``stages[name]``, and return True on success/skip."""
    if not enabled:
        rec = StageRecord(name=name, status=StageStatus.SKIPPED, elapsed_s=0.0)
        stages[name] = rec
        if on_stage_update:
            on_stage_update(name, rec)
        return True

    running = StageRecord(name=name, status=StageStatus.RUNNING)
    stages[name] = running
    if on_stage_update:
        on_stage_update(name, running)

    t0 = time.perf_counter()
    try:
        if cache is not None and restore_from_cache:
            cached = cache.load_json(name)
            if cached is not None:
                rec = StageRecord(
                    name=name,
                    status=StageStatus.DONE,
                    elapsed_s=round(time.perf_counter() - t0, 4),
                    cached=True,
                    artifacts=cached,
                )
                stages[name] = rec
                if on_stage_update:
                    on_stage_update(name, rec)
                return True

        artifacts = fn(ctx)
        if cache is not None:
            cache.save_json(name, artifacts)
        rec = StageRecord(
            name=name,
            status=StageStatus.DONE,
            elapsed_s=round(time.perf_counter() - t0, 4),
            cached=False,
            artifacts=artifacts,
        )
        stages[name] = rec
        if on_stage_update:
            on_stage_update(name, rec)
        return True
    except Exception as exc:
        log.exception("Pipeline stage %s failed: %s", name, exc)
        rec = StageRecord(
            name=name,
            status=StageStatus.FAILED,
            elapsed_s=round(time.perf_counter() - t0, 4),
            error=str(exc),
        )
        stages[name] = rec
        if on_stage_update:
            on_stage_update(name, rec)
        return False
    finally:
        gc.collect()


def _flush_live_preview(
    ctx: PipelineContext,
    logs: list[dict[str, Any]],
) -> None:
    sub_preview: dict[str, list[dict[str, Any]]] = {}
    for lang, p_str in ctx.subtitles.items():
        p = Path(p_str)
        if p.exists():
            try:
                cues = read_subtitles(p)[:8]
                sub_preview[lang] = [
                    {"start_s": c.start_s, "end_s": c.end_s, "text": c.text} for c in cues
                ]
            except Exception:
                continue

    selected_ids = ctx.highlights.selected_shot_ids if ctx.highlights else []
    chapters = (
        [{"start_s": sc.start_s, "end_s": sc.end_s, "title": sc.title} for sc in ctx.summary.scenes]
        if ctx.summary
        else []
    )
    tags: list[dict[str, Any]] = []
    if ctx.tags:
        for g in ctx.tags.genres:
            tags.append({"label": g, "category": "genre", "uncertain": False})
        for t in ctx.tags.themes:
            tags.append({"label": t, "category": "theme", "uncertain": False})
        for a in ctx.tags.content_advisory:
            if a.lower() != "none":
                tags.append({"label": a, "category": "advisory", "uncertain": True})

    src_size = ctx.input_path.stat().st_size if ctx.input_path.exists() else 0
    proxy_p = ctx.output_dir / "interim" / "proxy_480p.mp4"
    proxy_size = proxy_p.stat().st_size if proxy_p.exists() else src_size

    preview = JobPreviewResponse(
        job_id=ctx.job_id,
        video_id=ctx.video_id,
        duration_s=ctx.media_info.duration_s if ctx.media_info else 0.0,
        width=ctx.media_info.width if ctx.media_info else None,
        height=ctx.media_info.height if ctx.media_info else None,
        input_size_bytes=src_size,
        proxy_size_bytes=proxy_size,
        shots=ctx.shots,
        transcript=ctx.transcript[:12],
        subtitles_preview=sub_preview,
        shot_scores=ctx.shot_scores,
        selected_shot_ids=selected_ids,
        descriptions=ctx.descriptions,
        chapters=chapters,
        tags=tags,
        logs=list(logs),
    )
    write_live_preview(ctx.output_dir, preview)


def run_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    job_id: str = "local",
    video_id: str | None = None,
    options: PipelineOptions | None = None,
    cfg: AppConfig | None = None,
    vector_store: VectorStore | None = None,
    fingerprint_index: FingerprintIndex | None = None,
    on_stage_update: StageCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> PipelineManifest:
    """Execute the full StreamSense AI pipeline on ``video_path`` and write ``manifest.json``."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Input video not found: {src}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    app_cfg = cfg or load_config()
    opts = options or PipelineOptions()
    vid = video_id or src.stem

    ctx = PipelineContext(
        job_id=job_id,
        video_id=vid,
        input_path=src,
        output_dir=out_dir,
        cfg=app_cfg,
        options=opts,
        vector_store=vector_store,
        fingerprint_index=fingerprint_index,
    )

    sig = compute_media_signature(src)
    cache = StageCache(app_cfg.paths.cache_dir, sig) if opts.use_cache else None
    stages: dict[str, StageRecord] = {}
    t_start = time.perf_counter()
    activity_logs: list[dict[str, Any]] = [{"t_s": 0.0, "msg": "Job started", "highlight": True}]

    # Stage 1: Ingest is fatal if it fails.
    ingest_ok = _execute_stage("ingest", run_ingest_stage, ctx, cache, stages, on_stage_update)
    if not ingest_ok:
        manifest = PipelineManifest(
            job_id=job_id,
            video_id=vid,
            input_path=str(src),
            output_dir=str(out_dir),
            status=JobStatus.FAILED,
            tool_used=opts.tool,
            stages=stages,
            total_elapsed_s=round(time.perf_counter() - t_start, 3),
        )
        (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    activity_logs.insert(
        0,
        {
            "t_s": round(time.perf_counter() - t_start, 1),
            "msg": "Working copy and normalized audio ready",
            "highlight": True,
        },
    )
    _flush_live_preview(ctx, activity_logs)

    stage_plan: list[tuple[str, Callable[[PipelineContext], dict[str, Any]], bool]] = [
        ("shots", run_shots_stage, opts.run_shots),
        ("vision", run_vision_stage, opts.run_vision),
        ("audio_ai", run_audio_ai_stage, opts.run_audio_ai),
        ("speech", run_speech_stage, opts.run_speech),
        ("vlm", run_vlm_stage, opts.run_vlm),
        ("search", run_search_stage, opts.run_search_index),
        ("highlights", run_highlights_stage, opts.run_highlights),
        ("transcode", run_transcode_stage, opts.run_transcode),
    ]

    failures = 0
    cancelled = False
    for st_name, st_fn, is_enabled in stage_plan:
        if cancel_check is not None and cancel_check():
            cancelled = True
            rec = StageRecord(
                name=st_name,
                status=StageStatus.SKIPPED,
                error="Cancelled by user",
            )
            stages[st_name] = rec
            if on_stage_update:
                on_stage_update(st_name, rec)
            continue
        ok = _execute_stage(
            st_name,
            st_fn,
            ctx,
            cache,
            stages,
            on_stage_update,
            enabled=is_enabled,
        )
        if not ok:
            failures += 1
        elif is_enabled:
            activity_logs.insert(
                0,
                {
                    "t_s": round(time.perf_counter() - t_start, 1),
                    "msg": f"Completed stage: {st_name}",
                    "highlight": True,
                },
            )
            _flush_live_preview(ctx, activity_logs)

    if cancelled:
        final_status = JobStatus.CANCELLED
    elif failures == 0:
        final_status = JobStatus.DONE
    else:
        final_status = JobStatus.PARTIAL
    manifest = PipelineManifest(
        job_id=job_id,
        video_id=vid,
        input_path=str(src),
        output_dir=str(out_dir),
        status=final_status,
        tool_used=opts.tool,
        media_info=ctx.media_info,
        stages=stages,
        shots=ctx.shots,
        tracks_count=len(ctx.tracks),
        audio_events=ctx.audio_events,
        transcript=ctx.transcript,
        subtitles=ctx.subtitles,
        dubbed_videos=ctx.dubbed_videos,
        dubbed_audio_paths=ctx.dubbed_audio_paths,
        burned_video_path=ctx.burned_video_path,
        chapters_json_path=ctx.chapters_json_path,
        synopsis_txt_path=ctx.synopsis_txt_path,
        tags_csv_path=ctx.tags_csv_path,
        summary=ctx.summary,
        tags=ctx.tags,
        highlights=ctx.highlights,
        hls_playlist_path=ctx.hls_playlist_path,
        duplicate_matches=ctx.duplicate_matches,
        total_elapsed_s=round(time.perf_counter() - t_start, 3),
    )
    if opts.require_review and not cancelled:
        manifest = manifest.model_copy(update={"review_items": build_review_items(manifest)})
    _flush_live_preview(ctx, activity_logs)
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    log.info(
        "Pipeline job=%s (%s) finished with status=%s in %.2fs",
        job_id,
        vid,
        final_status,
        manifest.total_elapsed_s,
    )
    return manifest
