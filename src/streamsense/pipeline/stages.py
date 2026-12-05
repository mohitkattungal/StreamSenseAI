"""Modular stage functions invoked by the StreamSense end-to-end orchestrator.

Why this design:
    * Keeping each pipeline step as a small, typed function makes individual stages
      independently testable, cacheable, and replaceable without altering API routes
      or orchestrator control flow.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from streamsense.audio.classify import classify_audio_events
from streamsense.audio.enhance import enhance_audio
from streamsense.audio.extract import load_audio
from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.audio.loudness import normalize_loudness
from streamsense.config import REPO_ROOT, AppConfig
from streamsense.io.ffmpeg_ops import burn_subtitles, extract_audio, make_proxy
from streamsense.io.ffprobe import probe_media
from streamsense.pipeline.review import _write_tags_csv
from streamsense.schemas import (
    AudioEventSegment,
    DuplicateMatch,
    HighlightReelResult,
    JobStatus,
    MediaInfo,
    PipelineManifest,
    PipelineOptions,
    Shot,
    ShotDescription,
    ShotMetadata,
    TrackPoint,
    TranscriptSegment,
    VideoMetadataTags,
    VideoSummaryResult,
)
from streamsense.search.embeddings import (
    TextEmbedder,
    VisualEmbedder,
    compute_phash,
    embed_audio,
)
from streamsense.search.index import FaissStore, VectorStore
from streamsense.search.recommend import detect_duplicate_upload
from streamsense.speech.asr import transcribe_audio
from streamsense.speech.diarize import diarize_audio, merge_speakers_into_transcript
from streamsense.speech.dub import dub_video
from streamsense.speech.translate import segments_to_subtitle_files, translate_segments
from streamsense.video.highlights import assemble_highlight_reel, score_shots
from streamsense.video.shots import detect_shots, save_shots_json
from streamsense.video.transcode import transcode_abr_ladder
from streamsense.vision.track import track_video
from streamsense.vlm.scene_describe import describe_shots
from streamsense.vlm.summarize import summarize_video
from streamsense.vlm.tagging import tag_video

log = logging.getLogger(__name__)


@dataclass
class PipelineContext:
    """Mutable working state passed sequentially across pipeline stages."""

    job_id: str
    video_id: str
    input_path: Path
    output_dir: Path
    cfg: AppConfig
    options: PipelineOptions
    media_info: MediaInfo | None = None
    proxy_path: Path | None = None
    audio_wav: Path | None = None
    norm_audio_wav: Path | None = None
    enhanced_wav: Path | None = None
    vocals_wav: Path | None = None
    background_wav: Path | None = None
    shots: list[Shot] = field(default_factory=list)
    tracks: list[TrackPoint] = field(default_factory=list)
    audio_events: list[AudioEventSegment] = field(default_factory=list)
    transcript: list[TranscriptSegment] = field(default_factory=list)
    subtitles: dict[str, str] = field(default_factory=dict)
    dubbed_videos: dict[str, str] = field(default_factory=dict)
    dubbed_audio_paths: dict[str, str] = field(default_factory=dict)
    burned_video_path: str | None = None
    chapters_json_path: str | None = None
    synopsis_txt_path: str | None = None
    tags_csv_path: str | None = None
    descriptions: list[ShotDescription] = field(default_factory=list)
    summary: VideoSummaryResult | None = None
    tags: VideoMetadataTags | None = None
    highlights: HighlightReelResult | None = None
    shot_scores: list[dict[str, Any]] = field(default_factory=list)
    hls_playlist_path: str | None = None
    duplicate_matches: list[DuplicateMatch] = field(default_factory=list)
    vector_store: VectorStore | None = None
    fingerprint_index: FingerprintIndex | None = None


def _preset_params(ctx: PipelineContext) -> tuple[str, str, int, int, int]:
    """Return ``(shot_detector, asr_model, beam_size, yolo_imgsz, frame_stride)``."""
    preset = getattr(ctx.options, "quality_preset", "balanced")
    if preset == "fast":
        return ("histogram", "tiny", 1, 320, 3)
    if preset == "best":
        return (ctx.cfg.video.shot_detector, ctx.cfg.speech.asr_model, 5, 640, 1)
    return ("histogram", "base", 2, 384, 2)


def _save_thumbnail(video_path: Path, out_jpg: Path) -> str | None:
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 4:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, max(1, total // 5)))
            ok, frame = cap.read()
            if ok and frame is not None:
                out_jpg.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_jpg), frame)
                return str(out_jpg)
        finally:
            cap.release()
    except Exception:
        return None
    return None


def run_ingest_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Probe media, create a fast analysis proxy if needed, and extract normalized WAV."""
    info = probe_media(ctx.input_path)
    ctx.media_info = info

    work_dir = ctx.output_dir / "interim"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Create a 480p proxy only when source height exceeds target proxy height significantly.
    if info.height is not None and info.height > ctx.cfg.video.proxy_height + 120:
        proxy = make_proxy(
            ctx.input_path,
            work_dir / "proxy_480p.mp4",
            height=ctx.cfg.video.proxy_height,
            fps=ctx.cfg.video.target_fps,
        )
        ctx.proxy_path = proxy
    else:
        ctx.proxy_path = ctx.input_path

    if info.video_codec is not None:
        _save_thumbnail(ctx.proxy_path, ctx.output_dir / "thumbnail.jpg")

    artifacts: dict[str, Any] = {
        "duration_s": info.duration_s,
        "resolution": f"{info.width}x{info.height}",
        "has_audio": info.audio_codec is not None,
    }

    if info.audio_codec is not None:
        wav = extract_audio(
            ctx.input_path,
            work_dir / "audio_16k.wav",
            sr=ctx.cfg.audio.sample_rate,
            mono=True,
        )
        ctx.audio_wav = wav
        norm_wav = work_dir / "audio_16k_r128.wav"
        lufs_stats = normalize_loudness(
            wav,
            norm_wav,
            target_i=ctx.cfg.audio.target_lufs,
            sample_rate=ctx.cfg.audio.sample_rate,
        )
        ctx.norm_audio_wav = norm_wav
        artifacts["audio_wav"] = str(wav)
        artifacts["loudness_input_i"] = lufs_stats.input_i
        artifacts["loudness_output_i"] = lufs_stats.output_i

    return artifacts


def run_shots_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Detect shot boundaries and save middle keyframes."""
    src = ctx.proxy_path or ctx.input_path
    kf_dir = ctx.output_dir / "keyframes"
    shot_detector, _, _, _, _ = _preset_params(ctx)
    shots = detect_shots(
        src,
        detector=shot_detector,  # type: ignore[arg-type]
        threshold=ctx.cfg.video.shot_threshold,
        min_shot_len_s=ctx.cfg.video.min_shot_len_s,
        keyframes_dir=kf_dir,
    )
    if not shots and ctx.media_info is not None and ctx.media_info.duration_s > 0:
        fps = ctx.media_info.fps or float(ctx.cfg.video.target_fps)
        shots = [
            Shot(
                shot_id=0,
                start_s=0.0,
                end_s=ctx.media_info.duration_s,
                start_frame=0,
                end_frame=max(1, int(round(ctx.media_info.duration_s * fps))),
            )
        ]
    if ctx.options.max_shots is not None:
        shots = shots[: ctx.options.max_shots]
    ctx.shots = shots
    shots_json = save_shots_json(shots, ctx.output_dir / "shots.json")
    return {"num_shots": len(shots), "shots_json": str(shots_json)}


def run_vision_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Run YOLOv8 + ByteTrack tracking across the analysis video."""
    src = ctx.proxy_path or ctx.input_path
    _, _, _, yolo_imgsz, frame_stride = _preset_params(ctx)
    ft_path = REPO_ROOT / ctx.cfg.vision.finetuned_weights
    det_path = REPO_ROOT / ctx.cfg.vision.detector_weights
    weights: str | Path = (
        ft_path
        if ft_path.exists()
        else (det_path if det_path.exists() else ctx.cfg.vision.detector_weights)
    )
    tracks = track_video(
        src,
        weights=weights,
        tracker=ctx.cfg.vision.tracker,
        conf=ctx.cfg.vision.conf,
        iou=ctx.cfg.vision.iou,
        imgsz=yolo_imgsz,
        frame_stride=frame_stride,
    )
    ctx.tracks = tracks
    return {
        "num_tracks": len(tracks),
        "weights_used": str(weights),
        "imgsz": yolo_imgsz,
        "frame_stride": frame_stride,
    }


def run_audio_ai_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Classify OTT audio events, enhance speech, optionally separate stems, and fingerprint."""
    wav = ctx.norm_audio_wav or ctx.audio_wav
    if wav is None or not wav.exists():
        return {"skipped_reason": "no_audio_stream"}

    events = classify_audio_events(wav)
    ctx.audio_events = events

    work_dir = ctx.output_dir / "interim"
    enhanced = enhance_audio(
        wav,
        work_dir / "audio_enhanced.wav",
        backend=ctx.cfg.audio.enhance_backend,
    )
    ctx.enhanced_wav = enhanced

    if ctx.options.run_audio_separation:
        from streamsense.audio.separate import separate_stems

        sep = separate_stems(wav, work_dir / "stems", model_name=ctx.cfg.audio.separation_model)
        ctx.vocals_wav = Path(sep.vocals_path)
        ctx.background_wav = Path(sep.background_path)

    if ctx.fingerprint_index is not None:
        samples, sr = load_audio(wav, sr=16000, mono=True)
        existing_matches = ctx.fingerprint_index.identify_array(samples, sr=sr, top_k=3)
        for m in existing_matches:
            if m.track_id != ctx.video_id:
                ctx.duplicate_matches.append(
                    DuplicateMatch(
                        candidate_video_id=m.track_id,
                        audio_score=m.score,
                        visual_phash_similarity=0.0,
                        combined_score=round(m.confidence, 4),
                        is_duplicate=m.confidence >= 0.65,
                    )
                )
        ctx.fingerprint_index.index_array(ctx.video_id, samples, sr=sr)

    return {
        "num_audio_events": len(events),
        "enhanced_wav": str(enhanced),
        "separated": ctx.options.run_audio_separation,
    }


def run_speech_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Run Whisper ASR, diarisation, multilingual SRT/VTT subtitles, and optional dubbing."""
    wav = ctx.vocals_wav or ctx.enhanced_wav or ctx.norm_audio_wav or ctx.audio_wav
    if wav is None or not wav.exists():
        return {"skipped_reason": "no_audio_stream"}

    _, asr_model, beam_size, _, _ = _preset_params(ctx)
    segments = transcribe_audio(
        wav,
        model_size=asr_model,
        compute_type=ctx.cfg.speech.asr_compute_type,
        beam_size=beam_size,
        word_timestamps=False,
    )
    turns = diarize_audio(wav, backend="energy_fallback")
    segments = merge_speakers_into_transcript(segments, turns)
    ctx.transcript = segments

    sub_dir = ctx.output_dir / "subtitles"
    for lang in ctx.options.subtitle_langs:
        lang_segs = translate_segments(segments, lang) if segments else []
        srt_path, _vtt_path = segments_to_subtitle_files(
            lang_segs,
            sub_dir,
            stem=f"{ctx.video_id}_{lang}",
        )
        ctx.subtitles[lang] = str(srt_path)

    if (
        ctx.options.burn_subtitles
        and ctx.subtitles
        and ctx.media_info
        and ctx.media_info.video_codec
    ):
        primary_srt = next(iter(ctx.subtitles.values()))
        if Path(primary_srt).exists():
            try:
                burned = burn_subtitles(
                    ctx.input_path,
                    primary_srt,
                    sub_dir / f"{ctx.video_id}_burned.mp4",
                )
                ctx.burned_video_path = str(burned)
            except Exception as exc:
                log.warning("Burn subtitles skipped/failed: %s", exc)

    if ctx.options.run_dubbing and segments:
        dub_dir = ctx.output_dir / "dubbed"
        male_voices = {
            "en": "en-IN-PrabhatNeural",
            "hi": "hi-IN-MadhurNeural",
            "mr": "mr-IN-ManoharNeural",
        }
        for lang in ctx.options.dub_target_langs:
            try:
                translated_segs = translate_segments(segments, lang)
                voice_override = (
                    male_voices.get(lang) if ctx.options.voice_gender == "male" else None
                )
                res = dub_video(
                    ctx.input_path,
                    translated_segs,
                    dub_dir,
                    target_lang=lang,
                    background_wav=ctx.background_wav,
                    target_lufs=ctx.cfg.audio.target_lufs,
                    voice_override=voice_override,
                )
                if res.dubbed_audio_path:
                    ctx.dubbed_audio_paths[lang] = res.dubbed_audio_path
                if res.muxed_video_path:
                    ctx.dubbed_videos[lang] = res.muxed_video_path
            except Exception as exc:
                log.warning("Dubbing for %s skipped/failed: %s", lang, exc)

    from streamsense.speech.asr import _get_whisper_model

    _get_whisper_model.cache_clear()
    gc.collect()
    return {
        "num_segments": len(segments),
        "subtitles": ctx.subtitles,
        "dubbed_videos": ctx.dubbed_videos,
        "dubbed_audio_paths": ctx.dubbed_audio_paths,
        "burned_video_path": ctx.burned_video_path,
    }


def run_vlm_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Generate per-shot descriptions, scene chapters/recaps, and controlled-vocab OTT tags."""
    if not ctx.shots:
        return {"skipped_reason": "no_shots"}

    descriptions = describe_shots(ctx.shots, transcript=ctx.transcript, allow_fallback=True)
    ctx.descriptions = descriptions

    summary = summarize_video(
        ctx.shots,
        descriptions,
        transcript=ctx.transcript,
        allow_fallback=True,
    )
    ctx.summary = summary

    tags = tag_video(
        summary.synopsis_en,
        descriptions,
        transcript=ctx.transcript,
        allow_fallback=True,
    )
    ctx.tags = tags

    meta_dir = ctx.output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    if ctx.options.include_chapters:
        ch_path = meta_dir / f"{ctx.video_id}_chapters.json"
        ch_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        ctx.chapters_json_path = str(ch_path)
    if ctx.options.include_synopsis:
        sy_path = meta_dir / f"{ctx.video_id}_synopsis.txt"
        sy_lines = [
            f"Title: {ctx.video_id}",
            "",
            "English Synopsis:",
            summary.synopsis_en,
            "",
        ]
        if summary.recap_en:
            sy_lines.extend(["English Recap:", summary.recap_en, ""])
        if summary.recap_hi:
            sy_lines.extend(["Hindi Recap:", summary.recap_hi, ""])
        sy_path.write_text("\n".join(sy_lines), encoding="utf-8")
        ctx.synopsis_txt_path = str(sy_path)
    if ctx.options.include_tags:
        tg_path = meta_dir / f"{ctx.video_id}_tags.csv"
        manifest_stub = PipelineManifest(
            job_id=ctx.job_id,
            video_id=ctx.video_id,
            input_path=str(ctx.input_path),
            output_dir=str(ctx.output_dir),
            status=JobStatus.DONE,
            tags=tags,
        )
        _write_tags_csv(tg_path, manifest_stub)
        ctx.tags_csv_path = str(tg_path)

    return {
        "num_descriptions": len(descriptions),
        "num_scenes": len(summary.scenes),
        "genres": tags.genres,
        "chapters_json_path": ctx.chapters_json_path,
        "synopsis_txt_path": ctx.synopsis_txt_path,
        "tags_csv_path": ctx.tags_csv_path,
    }


def run_search_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Embed shots (visual/audio/text) and upsert them into the active vector index."""
    if not ctx.shots:
        return {"skipped_reason": "no_shots"}

    store = ctx.vector_store or FaissStore(use_hnsw=False)
    ctx.vector_store = store

    vis = VisualEmbedder(model_name=ctx.cfg.search.frame_model)
    txt = TextEmbedder()
    desc_map = {d.shot_id: d for d in ctx.descriptions}
    tags_list = (ctx.tags.genres + ctx.tags.themes) if ctx.tags else []

    audio_samples = None
    audio_sr = 16000
    wav = ctx.norm_audio_wav or ctx.audio_wav
    if wav is not None and wav.exists():
        audio_samples, audio_sr = load_audio(wav, sr=16000, mono=True)

    indexed = 0
    for shot in ctx.shots:
        vecs = {}
        phash: str | None = None
        if shot.keyframe_path and Path(shot.keyframe_path).exists():
            vecs["visual"] = vis.embed_image(shot.keyframe_path)
            phash = compute_phash(shot.keyframe_path)
        if audio_samples is not None:
            s_idx = int(shot.start_s * audio_sr)
            e_idx = max(s_idx + 1, int(shot.end_s * audio_sr))
            seg = audio_samples[s_idx:e_idx]
            if seg.size > 0:
                vecs["audio"] = embed_audio(seg, sr=audio_sr, backend="mfcc_mel")

        desc_txt = desc_map[shot.shot_id].description if shot.shot_id in desc_map else ""
        trans_txt = " ".join(
            seg.text
            for seg in ctx.transcript
            if seg.end_s >= shot.start_s and seg.start_s <= shot.end_s
        )
        combined_text = f"{desc_txt} {trans_txt}".strip()
        if combined_text:
            vecs["text"] = txt.embed(combined_text)

        if vecs:
            meta = ShotMetadata(
                video_id=ctx.video_id,
                shot_id=shot.shot_id,
                start_s=shot.start_s,
                end_s=shot.end_s,
                language=(ctx.tags.languages[0] if ctx.tags and ctx.tags.languages else "en"),
                genres=ctx.tags.genres if ctx.tags else [],
                tags=tags_list,
                keyframe_path=shot.keyframe_path,
                description=desc_txt,
                transcript=trans_txt,
                phash=phash,
            )
            store.upsert(f"{ctx.video_id}:{shot.shot_id}", vecs, meta)
            indexed += 1

    if ctx.fingerprint_index is not None and wav is not None and wav.exists():
        first_kf = next((s.keyframe_path for s in ctx.shots if s.keyframe_path), None)
        dup_hits = detect_duplicate_upload(
            query_audio_path=wav,
            query_keyframes=[first_kf] if first_kf else (),
            fingerprint_index=ctx.fingerprint_index,
            vector_store=store,
        )
        filtered = [d for d in dup_hits if d.candidate_video_id != ctx.video_id]
        if filtered:
            ctx.duplicate_matches = filtered

    from streamsense.search.embeddings import _load_openclip, _load_sentence_transformer

    _load_openclip.cache_clear()
    _load_sentence_transformer.cache_clear()
    gc.collect()
    return {"indexed_shots": indexed, "store_count": store.count()}


def run_highlights_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Score shots across 5 signals and build landscape, debug HUD, and 9:16 reels."""
    if not ctx.shots:
        return {"skipped_reason": "no_shots"}

    target_dur = ctx.options.target_reel_duration_s or ctx.cfg.highlights.target_duration_s
    scores = score_shots(
        ctx.input_path,
        ctx.shots,
        audio_wav_path=ctx.norm_audio_wav or ctx.audio_wav,
        tracks=ctx.tracks or None,
        transcript=ctx.transcript or None,
        audio_events=ctx.audio_events or None,
        vlm_descriptions=ctx.descriptions or None,
        weights=ctx.cfg.highlights.weights,
        target_duration_s=target_dur,
    )
    ctx.shot_scores = [
        {
            "shot_id": sc.shot_id,
            "start_s": sc.start_s,
            "end_s": sc.end_s,
            "total_score": sc.total_score,
            "selected": sc.selected,
        }
        for sc in scores
    ]
    reel = assemble_highlight_reel(
        ctx.input_path,
        ctx.shots,
        ctx.output_dir / "highlights",
        scores=scores,
        tracks=ctx.tracks or None,
        make_vertical=ctx.options.make_vertical,
        render_debug=(ctx.options.tool == "full"),
    )
    ctx.highlights = reel
    return {
        "reel_path": reel.reel_path,
        "vertical_reel_path": reel.vertical_reel_path,
        "selected_shots": reel.selected_shot_ids,
    }


def run_transcode_stage(ctx: PipelineContext) -> dict[str, Any]:
    """Optional ABR ladder + HLS packaging stage."""
    abr_dir = ctx.output_dir / "abr"
    result, _loudness = transcode_abr_ladder(
        ctx.input_path,
        abr_dir,
        target_lufs=ctx.cfg.audio.target_lufs,
    )
    ctx.hls_playlist_path = result.hls_playlist_path
    return {
        "num_renditions": len(result.renditions),
        "hls_playlist_path": result.hls_playlist_path,
    }
