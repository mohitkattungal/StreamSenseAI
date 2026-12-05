"""FastAPI route handlers for StreamSense AI ingestion, jobs, artifacts, search, and health."""

from __future__ import annotations

import inspect
import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

import torch
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, PlainTextResponse

from streamsense.api.deps import AppState, StateDep, limiter, verify_api_key
from streamsense.config import REPO_ROOT
from streamsense.pipeline.review import apply_review_action, build_preview_from_manifest
from streamsense.schemas import (
    DuplicateMatch,
    HealthResponse,
    HighlightReelResult,
    IngestExistingRequest,
    JobCreateResponse,
    JobPreviewResponse,
    JobStatus,
    JobStatusResponse,
    PipelineManifest,
    PipelineOptions,
    RebuildHighlightsRequest,
    ReviewActionRequest,
    ReviewItem,
    SearchHit,
    SearchQueryRequest,
    Shot,
    ShotHighlightScore,
    StageRecord,
    VideoRecommendation,
)
from streamsense.search.recommend import (
    detect_duplicate_upload,
    recommend_videos,
    search_text_to_clip,
)

log = logging.getLogger(__name__)

router = APIRouter()


def _run_job_background(
    state: AppState,
    job_id: str,
    video_id: str,
    input_path: Path,
    job_out_dir: Path,
    options: PipelineOptions,
) -> None:
    if state.is_cancelled(job_id):
        state.job_store.update_status(job_id, JobStatus.CANCELLED)
        return

    state.job_store.update_status(job_id, JobStatus.RUNNING)

    def _on_stage(name: str, rec: StageRecord) -> None:
        state.job_store.update_stage(job_id, name, rec)

    try:
        runner_kwargs: dict[str, Any] = {
            "job_id": job_id,
            "video_id": video_id,
            "options": options,
            "cfg": state.cfg,
            "vector_store": state.vector_store,
            "fingerprint_index": state.fingerprint_index,
            "on_stage_update": _on_stage,
        }
        sig = inspect.signature(state.pipeline_runner)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw or "cancel_check" in sig.parameters:
            runner_kwargs["cancel_check"] = lambda: state.is_cancelled(job_id)

        manifest = state.pipeline_runner(
            input_path,
            job_out_dir,
            **runner_kwargs,
        )
        manifest_path = job_out_dir / "manifest.json"
        if state.is_cancelled(job_id) and manifest.status != JobStatus.CANCELLED:
            manifest = manifest.model_copy(update={"status": JobStatus.CANCELLED})
        if not manifest_path.exists() or manifest.status == JobStatus.CANCELLED:
            manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        save_fn = getattr(state.vector_store, "save", None)
        if callable(save_fn) and state.vector_store.count() > 0:
            try:
                save_fn(state.output_root / "vector_index")
            except Exception as exc:
                log.warning("Failed to persist vector index: %s", exc)
        state.job_store.update_status(
            job_id,
            manifest.status,
            manifest_path=manifest_path,
        )
    except Exception as exc:
        log.exception("Background job %s crashed: %s", job_id, exc)
        state.job_store.update_status(job_id, JobStatus.FAILED, error=str(exc))


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(state: StateDep) -> HealthResponse:
    """Liveness and capability check."""
    cuda_ok = bool(torch.cuda.is_available())
    return HealthResponse(
        status="ok",
        device="cuda" if cuda_ok else "cpu",
        cuda_available=cuda_ok,
        ffmpeg_available=bool(
            __import__("shutil").which("ffmpeg")  # keep dynamic PATH checks working in tests
        ),
        search_backend=state.cfg.search.backend,
        jobs_total=state.job_store.count_jobs(),
    )


@router.get("/metrics", tags=["ops"])
def metrics(state: StateDep) -> dict[str, Any]:
    """Return latest evaluation metrics from ``reports/metrics.json`` plus live job counts."""
    metrics_path = REPO_ROOT / "reports" / "metrics.json"
    eval_metrics: dict[str, Any] = {}
    if metrics_path.exists():
        eval_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "jobs_total": state.job_store.count_jobs(),
        "indexed_points": state.vector_store.count(),
        "evaluation": eval_metrics,
    }


@router.post(
    "/videos/ingest",
    response_model=JobCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
    tags=["pipeline"],
)
@limiter.limit("10/minute")
async def ingest_video(
    request: Request,
    background_tasks: BackgroundTasks,
    state: StateDep,
    file: Annotated[UploadFile, File(...)],
    video_id: Annotated[str | None, Form()] = None,
    options_json: Annotated[str | None, Form()] = None,
) -> JobCreateResponse:
    """Upload a video and enqueue asynchronous end-to-end StreamSense processing."""
    opts = PipelineOptions()
    if options_json:
        try:
            opts = PipelineOptions.model_validate_json(options_json)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid options_json: {exc}",
            ) from exc

    job_id = uuid.uuid4().hex[:12]
    safe_name = Path(file.filename or "upload.mp4").name
    vid = video_id or f"{Path(safe_name).stem}_{job_id[:6]}"

    job_dir = state.output_root / "jobs" / job_id
    upload_dir = job_dir / "input"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dst_video = upload_dir / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    dst_video.write_bytes(content)

    created = state.job_store.create_job(job_id, vid, dst_video, job_dir)
    background_tasks.add_task(
        _run_job_background,
        state,
        job_id,
        vid,
        dst_video,
        job_dir,
        opts,
    )
    return JobCreateResponse(
        job_id=created.job_id,
        video_id=created.video_id,
        status=created.status,
        created_at=created.created_at,
    )


@router.post(
    "/jobs/from-library",
    response_model=JobCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
    tags=["pipeline"],
)
def run_from_library(
    body: IngestExistingRequest,
    background_tasks: BackgroundTasks,
    state: StateDep,
) -> JobCreateResponse:
    """Start a new tool job on a video that is already present in the library."""
    src_path = state.job_store.get_input_path(body.source_job_id)
    if src_path is None or not src_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Source library video not found",
        )
    job_id = uuid.uuid4().hex[:12]
    vid = body.video_id or f"{src_path.stem}_{job_id[:6]}"
    job_dir = state.output_root / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    created = state.job_store.create_job(job_id, vid, src_path, job_dir)
    background_tasks.add_task(
        _run_job_background,
        state,
        job_id,
        vid,
        src_path,
        job_dir,
        body.options,
    )
    return JobCreateResponse(
        job_id=created.job_id,
        video_id=created.video_id,
        status=created.status,
        created_at=created.created_at,
    )


@router.get("/jobs", response_model=list[JobStatusResponse], tags=["pipeline"])
def list_jobs(
    state: StateDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
) -> list[JobStatusResponse]:
    """List recent video-processing jobs."""
    return state.job_store.list_jobs(limit=limit)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["pipeline"])
def get_job(job_id: str, state: StateDep) -> JobStatusResponse:
    """Fetch current job status and per-stage progress."""
    job = state.job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return job


@router.get("/jobs/{job_id}/preview", response_model=JobPreviewResponse, tags=["pipeline"])
def get_job_preview(job_id: str, state: StateDep) -> JobPreviewResponse:
    """Fetch progressive live preview (shots, transcript lines, scores) for a job."""
    job = state.job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if job.manifest_path and Path(job.manifest_path).exists():
        manifest = PipelineManifest.model_validate_json(
            Path(job.manifest_path).read_text(encoding="utf-8")
        )
        return build_preview_from_manifest(manifest)
    preview_path = state.output_root / "jobs" / job_id / "preview.json"
    if preview_path.exists():
        return JobPreviewResponse.model_validate_json(preview_path.read_text(encoding="utf-8"))
    return JobPreviewResponse(job_id=job_id, video_id=job.video_id)


@router.get("/library", tags=["artifacts"])
def list_library(
    state: StateDep, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> list[dict[str, Any]]:
    """List workspace videos with capabilities, pending reviews, and downloadable artifacts."""
    jobs = state.job_store.list_jobs(limit=limit)
    items: list[dict[str, Any]] = []
    for job in jobs:
        src_path = state.job_store.get_input_path(job.job_id)
        entry: dict[str, Any] = {
            "job_id": job.job_id,
            "video_id": job.video_id,
            "filename": src_path.name if src_path else f"{job.video_id}.mp4",
            "status": job.status.value,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "tool_used": "full",
            "duration_s": None,
            "width": None,
            "height": None,
            "subtitle_langs": [],
            "dub_langs": [],
            "has_highlights": False,
            "has_vertical_highlights": False,
            "has_tags": False,
            "has_burned_video": False,
            "pending_reviews": 0,
            "has_thumbnail": (state.output_root / "jobs" / job.job_id / "thumbnail.jpg").exists(),
        }
        if job.manifest_path and Path(job.manifest_path).exists():
            try:
                manifest = PipelineManifest.model_validate_json(
                    Path(job.manifest_path).read_text(encoding="utf-8")
                )
                entry["tool_used"] = manifest.tool_used
                if manifest.media_info:
                    entry["duration_s"] = manifest.media_info.duration_s
                    entry["width"] = manifest.media_info.width
                    entry["height"] = manifest.media_info.height
                entry["subtitle_langs"] = list(manifest.subtitles.keys())
                entry["dub_langs"] = list(manifest.dubbed_videos.keys())
                entry["has_highlights"] = bool(
                    manifest.highlights and manifest.highlights.reel_path
                )
                entry["has_vertical_highlights"] = bool(
                    manifest.highlights and manifest.highlights.vertical_reel_path
                )
                entry["has_tags"] = bool(manifest.summary or manifest.tags)
                entry["has_burned_video"] = bool(manifest.burned_video_path)
                entry["pending_reviews"] = sum(
                    1 for r in manifest.review_items if r.status in {"pending", "redo"}
                )
            except Exception:
                pass
        items.append(entry)
    return items


@router.get("/review", response_model=list[ReviewItem], tags=["review"])
def get_review_queue(
    state: StateDep,
    include_resolved: bool = False,
) -> list[ReviewItem]:
    """Return human-review items across all processed jobs."""
    collected: list[ReviewItem] = []
    for job in state.job_store.list_jobs(limit=50):
        if not job.manifest_path or not Path(job.manifest_path).exists():
            continue
        try:
            manifest = PipelineManifest.model_validate_json(
                Path(job.manifest_path).read_text(encoding="utf-8")
            )
        except Exception:
            continue
        for item in manifest.review_items:
            if include_resolved or item.status in {"pending", "redo"}:
                collected.append(item)
    return collected


@router.post(
    "/review/{job_id}/{item_id}",
    response_model=ReviewItem,
    dependencies=[Depends(verify_api_key)],
    tags=["review"],
)
def act_on_review_item(
    job_id: str,
    item_id: str,
    body: ReviewActionRequest,
    state: StateDep,
) -> ReviewItem:
    """Apply an employee decision to a review item and persist SRT/VTT/tag edits."""
    job = state.job_store.get_job(job_id)
    if job is None or not job.manifest_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Manifest not ready")
    m_path = Path(job.manifest_path)
    if not m_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Manifest missing")
    manifest = PipelineManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    try:
        updated_manifest, updated_item = apply_review_action(manifest, item_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    m_path.write_text(updated_manifest.model_dump_json(indent=2), encoding="utf-8")
    return updated_item


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=JobStatusResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["pipeline"],
)
def cancel_job(job_id: str, state: StateDep) -> JobStatusResponse:
    """Cooperatively cancel a queued or running video-processing job."""
    job = state.job_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    state.request_cancel(job_id)
    if job.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
        state.job_store.update_status(
            job_id,
            JobStatus.CANCELLED,
            error="Cancelled by user",
        )
    updated = state.job_store.get_job(job_id)
    assert updated is not None
    return updated


@router.get("/videos/{job_id}/manifest", response_model=PipelineManifest, tags=["artifacts"])
def get_manifest(job_id: str, state: StateDep) -> PipelineManifest:
    """Return the full :class:`PipelineManifest` JSON for a finished/partial job."""
    job = state.job_store.get_job(job_id)
    if job is None or not job.manifest_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Manifest not ready")
    m_path = Path(job.manifest_path)
    if not m_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Manifest file missing")
    return PipelineManifest.model_validate_json(m_path.read_text(encoding="utf-8"))


@router.get("/videos/{job_id}/subtitles/{lang}", tags=["artifacts"])
def get_subtitles(
    job_id: str,
    lang: str,
    state: StateDep,
    fmt: Annotated[str, Query(pattern="^(srt|vtt)$")] = "srt",
) -> PlainTextResponse:
    """Download generated SRT or WebVTT subtitles for ``job_id`` and ``lang``."""
    manifest = get_manifest(job_id, state)
    srt_path_str = manifest.subtitles.get(lang)
    if not srt_path_str:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Subtitles not available for language '{lang}'",
        )
    target = Path(srt_path_str)
    if fmt == "vtt":
        target = target.with_suffix(".vtt")
    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subtitle file missing")
    media_type = "text/vtt" if fmt == "vtt" else "application/x-subrip"
    return PlainTextResponse(target.read_text(encoding="utf-8"), media_type=media_type)


@router.get("/videos/{job_id}/highlights", tags=["artifacts"])
def get_highlights_video(
    job_id: str,
    state: StateDep,
    variant: Annotated[str, Query(pattern="^(landscape|vertical|debug)$")] = "landscape",
) -> FileResponse:
    """Stream or download the assembled highlight reel (landscape, vertical 9:16, or debug)."""
    manifest = get_manifest(job_id, state)
    if manifest.highlights is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Highlights not generated"
        )
    if variant == "vertical":
        path_str = manifest.highlights.vertical_reel_path
    elif variant == "debug":
        path_str = manifest.highlights.debug_overlay_path
    else:
        path_str = manifest.highlights.reel_path

    if not path_str or not Path(path_str).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Highlight variant '{variant}' unavailable",
        )
    return FileResponse(path_str, media_type="video/mp4", filename=Path(path_str).name)


@router.get("/videos/{job_id}/source", tags=["artifacts"])
def get_source_video(job_id: str, state: StateDep) -> FileResponse:
    """Stream the original uploaded source video for side-by-side editor comparison."""
    src_path = state.job_store.get_input_path(job_id)
    if src_path is None or not src_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source video not found")
    return FileResponse(str(src_path), media_type="video/mp4", filename=src_path.name)


@router.get("/videos/{job_id}/dubbed/{lang}", tags=["artifacts"])
def get_dubbed_video(job_id: str, lang: str, state: StateDep) -> FileResponse:
    """Stream a generated dubbed MP4 track for ``lang``."""
    manifest = get_manifest(job_id, state)
    dub_path = manifest.dubbed_videos.get(lang)
    if not dub_path or not Path(dub_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dubbed video unavailable for language '{lang}'",
        )
    return FileResponse(dub_path, media_type="video/mp4", filename=Path(dub_path).name)


@router.get("/videos/{job_id}/thumbnail", tags=["artifacts"])
def get_video_thumbnail(job_id: str, state: StateDep) -> FileResponse:
    """Serve the poster JPEG frame for a video job."""
    thumb = state.output_root / "jobs" / job_id / "thumbnail.jpg"
    if thumb.exists():
        return FileResponse(str(thumb), media_type="image/jpeg", filename=thumb.name)
    kf_dir = state.output_root / "jobs" / job_id / "keyframes"
    if kf_dir.exists():
        first_jpg = next(iter(sorted(kf_dir.glob("*.jpg"))), None)
        if first_jpg is not None:
            return FileResponse(str(first_jpg), media_type="image/jpeg", filename=first_jpg.name)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail not available")


@router.get("/videos/{job_id}/shots/{shot_id}/frame", tags=["artifacts"])
def get_shot_frame(job_id: str, shot_id: int, state: StateDep) -> FileResponse:
    """Serve a shot's extracted JPEG keyframe (works during live jobs too)."""
    kf_dir = state.output_root / "jobs" / job_id / "keyframes"
    candidate = kf_dir / f"shot_{shot_id:04d}.jpg"
    if candidate.exists():
        return FileResponse(str(candidate), media_type="image/jpeg", filename=candidate.name)
    preview_path = state.output_root / "jobs" / job_id / "preview.json"
    if preview_path.exists():
        prev = JobPreviewResponse.model_validate_json(preview_path.read_text(encoding="utf-8"))
        for sh in prev.shots:
            if sh.shot_id == shot_id and sh.keyframe_path and Path(sh.keyframe_path).exists():
                return FileResponse(
                    sh.keyframe_path,
                    media_type="image/jpeg",
                    filename=Path(sh.keyframe_path).name,
                )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Shot keyframe not available")


@router.get("/videos/{job_id}/artifacts/{kind}", tags=["artifacts"])
def get_named_artifact(job_id: str, kind: str, state: StateDep) -> FileResponse:
    """Download extra Desk artifacts (burned MP4, voice WAV, chapters, synopsis, tags)."""
    manifest = get_manifest(job_id, state)
    target_str: str | None = None
    media_type = "application/octet-stream"
    if kind == "burned":
        target_str = manifest.burned_video_path
        media_type = "video/mp4"
    elif kind == "chapters_json":
        target_str = manifest.chapters_json_path
        media_type = "application/json"
    elif kind == "synopsis_txt":
        target_str = manifest.synopsis_txt_path
        media_type = "text/plain"
    elif kind == "tags_csv":
        target_str = manifest.tags_csv_path
        media_type = "text/csv"
    elif kind.startswith("dub_audio_"):
        lang = kind.removeprefix("dub_audio_")
        target_str = manifest.dubbed_audio_paths.get(lang)
        media_type = "audio/wav"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unknown artifact: {kind}"
        )

    if not target_str or not Path(target_str).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Artifact '{kind}' unavailable"
        )
    return FileResponse(target_str, media_type=media_type, filename=Path(target_str).name)


@router.get("/videos/{job_id}/hls/{file_path:path}", tags=["artifacts"])
def get_hls_asset(job_id: str, file_path: str, state: StateDep) -> FileResponse:
    """Serve HLS playlist (.m3u8) and transport segments (.ts) for adaptive playback."""
    manifest = get_manifest(job_id, state)
    if not manifest.hls_playlist_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="HLS stream not generated"
        )
    hls_dir = Path(manifest.hls_playlist_path).parent.resolve()
    target = (hls_dir / file_path).resolve()
    if not target.is_relative_to(hls_dir) or not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="HLS asset not found")
    media_type = "application/vnd.apple.mpegurl" if target.suffix == ".m3u8" else "video/mp2t"
    return FileResponse(str(target), media_type=media_type, filename=target.name)


@router.post(
    "/videos/{job_id}/highlights/rebuild",
    response_model=HighlightReelResult,
    dependencies=[Depends(verify_api_key)],
    tags=["artifacts"],
)
def rebuild_highlights(
    job_id: str,
    body: RebuildHighlightsRequest,
    state: StateDep,
) -> HighlightReelResult:
    """Rebuild highlight reels from employee-chosen shots or a custom trim interval."""
    from streamsense.video.highlights import assemble_highlight_reel

    job = state.job_store.get_job(job_id)
    if job is None or not job.manifest_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Manifest not ready")
    m_path = Path(job.manifest_path)
    manifest = PipelineManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    src_path = Path(manifest.input_path)
    if not src_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source video missing")

    if body.custom_start_s is not None and body.custom_end_s is not None:
        fps = manifest.media_info.fps if manifest.media_info and manifest.media_info.fps else 25.0
        custom_shot = Shot(
            shot_id=0,
            start_s=body.custom_start_s,
            end_s=body.custom_end_s,
            start_frame=int(round(body.custom_start_s * fps)),
            end_frame=max(1, int(round(body.custom_end_s * fps))),
        )
        custom_score = ShotHighlightScore(
            shot_id=0,
            start_s=body.custom_start_s,
            end_s=body.custom_end_s,
            motion=1.0,
            audio_energy=1.0,
            object_activity=1.0,
            speech_excitement=1.0,
            vlm_score=1.0,
            total_score=1.0,
            selected=True,
        )
        new_reel = assemble_highlight_reel(
            src_path,
            [custom_shot],
            Path(manifest.output_dir) / "highlights",
            scores=[custom_score],
            crossfade_s=0.0,
            make_vertical=body.make_vertical,
            render_debug=body.render_debug,
        )
    else:
        if not manifest.shots:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="No detected shots to assemble"
            )
        chosen = (
            set(body.shot_ids) if body.shot_ids is not None else {s.shot_id for s in manifest.shots}
        )
        if not chosen:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least one shot"
            )
        existing_by_id = (
            {sc.shot_id: sc for sc in manifest.highlights.scores} if manifest.highlights else {}
        )
        updated_scores: list[ShotHighlightScore] = []
        for s in manifest.shots:
            base = existing_by_id.get(s.shot_id)
            if base is not None:
                updated_scores.append(base.model_copy(update={"selected": s.shot_id in chosen}))
            else:
                updated_scores.append(
                    ShotHighlightScore(
                        shot_id=s.shot_id,
                        start_s=s.start_s,
                        end_s=s.end_s,
                        motion=0.5,
                        audio_energy=0.5,
                        object_activity=0.5,
                        speech_excitement=0.5,
                        vlm_score=0.5,
                        total_score=0.5,
                        selected=s.shot_id in chosen,
                    )
                )
        new_reel = assemble_highlight_reel(
            src_path,
            manifest.shots,
            Path(manifest.output_dir) / "highlights",
            scores=updated_scores,
            crossfade_s=body.crossfade_s,
            make_vertical=body.make_vertical,
            render_debug=body.render_debug,
        )

    updated_manifest = manifest.model_copy(update={"highlights": new_reel})
    m_path.write_text(updated_manifest.model_dump_json(indent=2), encoding="utf-8")
    return new_reel


@router.post(
    "/search",
    response_model=list[SearchHit],
    dependencies=[Depends(verify_api_key)],
    tags=["search"],
)
@limiter.limit("30/minute")
def search_clips(
    request: Request,
    body: SearchQueryRequest,
    state: StateDep,
) -> list[SearchHit]:
    """Natural-language multimodal clip search across indexed shots."""
    if state.vector_store.count() == 0:
        return []
    filters: dict[str, Any] = {}
    if body.language:
        filters["language"] = body.language
    if body.genre:
        filters["genres"] = body.genre
    return search_text_to_clip(
        state.vector_store,
        body.query,
        visual_embedder=state.get_visual_embedder(),
        text_embedder=state.get_text_embedder(),
        top_k=body.top_k,
        filters=filters or None,
    )


@router.get(
    "/recommendations/{video_id}",
    response_model=list[VideoRecommendation],
    tags=["search"],
)
def get_recommendations(
    video_id: str,
    state: StateDep,
    top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    diversity: Annotated[float, Query(ge=0.0, le=1.0)] = 0.7,
) -> list[VideoRecommendation]:
    """Recommend similar OTT videos via pooled shot similarity and MMR diversity re-ranking."""
    if state.vector_store.count() == 0:
        return []
    return recommend_videos(
        state.vector_store,
        video_id,
        top_k=top_k,
        lambda_mult=diversity,
    )


@router.post(
    "/duplicates/check",
    response_model=list[DuplicateMatch],
    dependencies=[Depends(verify_api_key)],
    tags=["search"],
)
async def check_duplicate(
    state: StateDep,
    file: Annotated[UploadFile, File(...)],
) -> list[DuplicateMatch]:
    """Upload a short WAV/MP4 clip and check for near-duplicate audio matches."""
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_bytes(await file.read())
        if suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}:
            wav_path = tmp_path
        else:
            from streamsense.io.ffmpeg_ops import extract_audio

            wav_path = tmp_path.with_suffix(".wav")
            extract_audio(tmp_path, wav_path, sr=16000, mono=True)
        return detect_duplicate_upload(
            query_audio_path=wav_path,
            fingerprint_index=state.fingerprint_index,
            vector_store=state.vector_store,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        tmp_path.with_suffix(".wav").unlink(missing_ok=True)
