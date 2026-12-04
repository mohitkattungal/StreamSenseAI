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
from streamsense.pipeline.cache import StageCache, compute_media_signature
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

    # Stage 1: Ingest is fatal if it fails.
    ingest_ok = _execute_stage("ingest", run_ingest_stage, ctx, cache, stages, on_stage_update)
    if not ingest_ok:
        manifest = PipelineManifest(
            job_id=job_id,
            video_id=vid,
            input_path=str(src),
            output_dir=str(out_dir),
            status=JobStatus.FAILED,
            stages=stages,
            total_elapsed_s=round(time.perf_counter() - t_start, 3),
        )
        (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    stage_plan: list[tuple[str, Callable[[PipelineContext], dict[str, Any]], bool]] = [
        ("shots", run_shots_stage, True),
        ("vision", run_vision_stage, opts.run_vision),
        ("audio_ai", run_audio_ai_stage, True),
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
        media_info=ctx.media_info,
        stages=stages,
        shots=ctx.shots,
        tracks_count=len(ctx.tracks),
        audio_events=ctx.audio_events,
        transcript=ctx.transcript,
        subtitles=ctx.subtitles,
        dubbed_videos=ctx.dubbed_videos,
        summary=ctx.summary,
        tags=ctx.tags,
        highlights=ctx.highlights,
        hls_playlist_path=ctx.hls_playlist_path,
        duplicate_matches=ctx.duplicate_matches,
        total_elapsed_s=round(time.perf_counter() - t_start, 3),
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    log.info(
        "Pipeline job=%s (%s) finished with status=%s in %.2fs",
        job_id,
        vid,
        final_status,
        manifest.total_elapsed_s,
    )
    return manifest
