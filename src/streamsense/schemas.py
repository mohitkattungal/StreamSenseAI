"""Shared Pydantic models. Grows phase by phase; P0 defines only core cross-module types."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Shot(BaseModel):
    """A contiguous run of frames between two cuts."""

    shot_id: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    keyframe_path: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Shot:
        if self.end_s < self.start_s or self.end_frame < self.start_frame:
            raise ValueError("shot end must not precede start")
        return self

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    PARTIAL = "partial"  # some stages failed, others produced artifacts
    FAILED = "failed"
    CANCELLED = "cancelled"


class MediaInfo(BaseModel):
    """Technical metadata extracted by ffprobe."""

    path: str
    container: str
    duration_s: float = Field(ge=0)
    bitrate_bps: int | None = Field(default=None, ge=0)
    num_streams: int = Field(ge=0)
    video_codec: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0)
    r_fps: float | None = Field(default=None, gt=0)
    avg_fps: float | None = Field(default=None, gt=0)
    is_vfr: bool = False
    pix_fmt: str | None = None
    audio_codec: str | None = None
    sample_rate: int | None = Field(default=None, gt=0)
    channels: int | None = Field(default=None, gt=0)


class SubtitleCue(BaseModel):
    """A single timed subtitle block (SRT / WebVTT)."""

    index: int = Field(ge=1)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _ordered(self) -> SubtitleCue:
        if self.end_s < self.start_s:
            raise ValueError("subtitle cue end_s must not precede start_s")
        return self

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class LoudnessStats(BaseModel):
    """EBU R128 loudness measurements from FFmpeg loudnorm."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float
    target_i: float
    output_i: float | None = None
    output_tp: float | None = None
    output_lra: float | None = None
    two_pass_applied: bool = True


class RenditionInfo(BaseModel):
    """Metadata for a single transcoded ABR video rendition."""

    label: str
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    bitrate_kbps: float = Field(ge=0)
    size_bytes: int = Field(ge=0)
    crf: int = Field(ge=0)


class TranscodeResult(BaseModel):
    """Output bundle from ABR ladder + HLS transcoding."""

    renditions: list[RenditionInfo]
    hls_playlist_path: str | None = None
    hls_segment_dir: str | None = None


class Detection(BaseModel):
    """Single object detection from a video frame."""

    frame: int = Field(ge=0)
    t: float = Field(ge=0)
    cls_id: int = Field(ge=0)
    cls: str
    conf: float = Field(ge=0, le=1)
    xyxy: tuple[float, float, float, float]


class TrackPoint(BaseModel):
    """Tracked object bounding box at a single frame."""

    frame: int = Field(ge=0)
    t: float = Field(ge=0)
    track_id: int = Field(ge=0)
    cls_id: int = Field(ge=0)
    cls: str
    conf: float = Field(ge=0, le=1)
    xyxy: tuple[float, float, float, float]
    speed_px_s: float = Field(default=0.0, ge=0)


class TrackSummary(BaseModel):
    """Aggregated trajectory statistics for one tracked object ID."""

    track_id: int = Field(ge=0)
    cls: str
    first_t: float = Field(ge=0)
    last_t: float = Field(ge=0)
    dwell_s: float = Field(ge=0)
    num_points: int = Field(ge=1)
    mean_speed_px_s: float = Field(ge=0)
    mean_area_ratio: float = Field(ge=0)


class SegmentationFrame(BaseModel):
    """Per-frame foreground/person mask coverage metrics."""

    frame: int = Field(ge=0)
    t: float = Field(ge=0)
    subject_area_ratio: float = Field(ge=0, le=1)
    person_area_ratio: float = Field(ge=0, le=1)
    num_instances: int = Field(ge=0)


class SeparationResult(BaseModel):
    """Paths and metadata produced by audio source separation."""

    model_config = ConfigDict(protected_namespaces=())

    vocals_path: str
    background_path: str
    sample_rate: int = Field(gt=0)
    duration_s: float = Field(ge=0)
    model_name: str


class FingerprintMatch(BaseModel):
    """Candidate match returned by Shazam-style audio fingerprint lookup."""

    track_id: str
    score: int = Field(ge=0)
    offset_frames: int
    offset_s: float
    confidence: float = Field(ge=0, le=1)


class AudioSegmentClass(StrEnum):
    """Coarse OTT audio event classes."""

    SPEECH = "speech"
    MUSIC = "music"
    SILENCE = "silence"
    APPLAUSE_CROWD = "applause_crowd"


class AudioEventSegment(BaseModel):
    """Time-bounded audio classification segment."""

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    label: AudioSegmentClass
    confidence: float = Field(ge=0, le=1)
    rms_db: float

    @model_validator(mode="after")
    def _ordered(self) -> AudioEventSegment:
        if self.end_s < self.start_s:
            raise ValueError("audio segment end_s must not precede start_s")
        return self


class WordTimestamp(BaseModel):
    """Single word timing returned by Whisper ASR."""

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    word: str
    probability: float = Field(default=1.0, ge=0, le=1)


class TranscriptSegment(BaseModel):
    """Timed ASR / translated utterance with optional speaker label and word timings."""

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    text: str
    lang: str
    avg_logprob: float = 0.0
    speaker: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ordered(self) -> TranscriptSegment:
        if self.end_s < self.start_s:
            raise ValueError("transcript segment end_s must not precede start_s")
        return self


class SpeakerTurn(BaseModel):
    """Speaker diarisation turn interval."""

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    speaker: str


class DubbingResult(BaseModel):
    """Artifacts and diagnostics produced by multilingual TTS dubbing."""

    target_lang: str
    dubbed_audio_path: str
    muxed_video_path: str | None = None
    num_segments: int = Field(ge=0)
    shortened_segments: int = Field(default=0, ge=0)


class ShotDescription(BaseModel):
    """Structured VLM scene understanding for a single video shot."""

    shot_id: int = Field(ge=0)
    description: str
    setting: str = "unknown"
    objects: list[str] = Field(default_factory=list)
    people_count: int = Field(default=0, ge=0)
    actions: list[str] = Field(default_factory=list)
    mood: str = "neutral"
    event: str = "none"
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    safety_flags: list[str] = Field(default_factory=lambda: ["none"])
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class SceneSummary(BaseModel):
    """Merged multi-shot scene with grounded evidence citations."""

    scene_id: int = Field(ge=0)
    shot_ids: list[int] = Field(default_factory=list)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    title: str
    summary: str
    key_events: list[str] = Field(default_factory=list)
    evidence_shot_ids: list[int] = Field(default_factory=list)
    evidence_timestamps: list[str] = Field(default_factory=list)


class ChapterItem(BaseModel):
    """YouTube/OTT chapter marker."""

    chapter_id: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    timestamp: str
    title: str
    evidence_shot_ids: list[int] = Field(default_factory=list)


class VideoSummaryResult(BaseModel):
    """Scenes, chapters, synopsis, bilingual recaps, and grounding audit."""

    scenes: list[SceneSummary]
    chapters: list[ChapterItem]
    synopsis_en: str
    recap_en: str
    recap_hi: str
    grounding_checks: int = Field(default=0, ge=0)
    grounding_disagreements: int = Field(default=0, ge=0)
    grounding_disagreement_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class EntityTags(BaseModel):
    """Named entities extracted from video scenes and transcript."""

    people: list[str] = Field(default_factory=list)
    teams: list[str] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)


class VideoMetadataTags(BaseModel):
    """Controlled-vocabulary OTT metadata tags plus entities and keywords."""

    genres: list[str] = Field(default_factory=list)
    moods: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    content_advisory: list[str] = Field(default_factory=lambda: ["none"])
    languages: list[str] = Field(default_factory=list)
    entities: EntityTags = Field(default_factory=EntityTags)
    keywords: list[str] = Field(default_factory=list)
    mapped_out_of_vocab: dict[str, str] = Field(default_factory=dict)


class ShotMetadata(BaseModel):
    """Metadata payload indexed alongside multimodal shot embeddings."""

    video_id: str
    shot_id: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    language: str = "en"
    genres: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    keyframe_path: str | None = None
    description: str = ""
    transcript: str = ""
    phash: str | None = None


class SearchHit(BaseModel):
    """Single shot or clip retrieved from vector search."""

    point_id: str
    video_id: str
    shot_id: int = Field(ge=0)
    score: float
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VideoRecommendation(BaseModel):
    """Video-level content recommendation after mean+max pooling and MMR re-ranking."""

    video_id: str
    score: float
    mmr_score: float
    genres: list[str] = Field(default_factory=list)
    language: str = "en"
    num_shots: int = Field(ge=0)


class DuplicateMatch(BaseModel):
    """Near-duplicate / re-upload detection result fusing audio fingerprint + pHash."""

    candidate_video_id: str
    audio_score: int = Field(ge=0)
    visual_phash_similarity: float = Field(ge=0.0, le=1.0)
    combined_score: float = Field(ge=0.0, le=1.0)
    is_duplicate: bool


class ShotHighlightScore(BaseModel):
    """Per-shot multimodal highlight score breakdown (5 signals in [0, 1])."""

    shot_id: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    motion: float = Field(ge=0.0, le=1.0)
    audio_energy: float = Field(ge=0.0, le=1.0)
    object_activity: float = Field(ge=0.0, le=1.0)
    speech_excitement: float = Field(ge=0.0, le=1.0)
    vlm_score: float = Field(ge=0.0, le=1.0)
    total_score: float = Field(ge=0.0, le=1.0)
    selected: bool = False


class HighlightReelResult(BaseModel):
    """Outputs generated by automated highlight extraction and 9:16 reframing."""

    reel_path: str
    vertical_reel_path: str | None = None
    debug_overlay_path: str | None = None
    total_duration_s: float = Field(ge=0.0)
    selected_shot_ids: list[int] = Field(default_factory=list)
    scores: list[ShotHighlightScore] = Field(default_factory=list)


class ReframeResult(BaseModel):
    """Metadata describing a 16:9-to-9:16 subject-tracked crop reframe."""

    output_path: str
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    target_width: int = Field(gt=0)
    target_height: int = Field(gt=0)
    num_frames: int = Field(ge=0)
    mean_crop_center_x: float = Field(ge=0.0)
    jitter_reduction_ratio: float = Field(ge=0.0)


class ReviewItem(BaseModel):
    """A flagged subtitle cue, dubbing line, catalogue tag, or duplicate match for human review."""

    item_id: str
    job_id: str
    video_id: str
    video_title: str
    tool: Literal["sub", "dub", "reel", "tags", "check"]
    kind: Literal["cue", "dub", "tag", "dup"]
    team: Literal["sub", "loc", "soc", "arc"]
    subtitle_label: str
    lang: str = "en"
    cue_index: int | None = None
    timestamp_s: float = Field(default=0.0, ge=0.0)
    duration_s: float = Field(default=2.5, ge=0.1)
    text: str = ""
    reason: str = ""
    shot_id: int | None = None
    candidate_video_id: str | None = None
    similarity_score: float | None = None
    tag_name: str | None = None
    status: Literal["pending", "approved", "removed", "redo"] = "pending"


class ReviewActionRequest(BaseModel):
    """Human decision applied to a flagged item in the Review queue."""

    action: Literal["approve", "redo", "remove", "duplicate", "keep_both", "skip"]
    edited_text: str | None = None


class JobPreviewResponse(BaseModel):
    """Live progressive artifacts generated while a job is running."""

    job_id: str
    video_id: str
    duration_s: float = 0.0
    width: int | None = None
    height: int | None = None
    input_size_bytes: int = 0
    proxy_size_bytes: int = 0
    shots: list[Shot] = Field(default_factory=list)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    subtitles_preview: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    shot_scores: list[dict[str, Any]] = Field(default_factory=list)
    selected_shot_ids: list[int] = Field(default_factory=list)
    descriptions: list[ShotDescription] = Field(default_factory=list)
    chapters: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[dict[str, Any]] = Field(default_factory=list)
    logs: list[dict[str, Any]] = Field(default_factory=list)


class PipelineOptions(BaseModel):
    """Stage toggles and parameters controlling end-to-end pipeline execution."""

    tool: Literal["full", "sub", "dub", "reel", "tags"] = "full"
    run_shots: bool = True
    run_vision: bool = True
    run_audio_ai: bool = True
    run_audio_separation: bool = False
    run_speech: bool = True
    run_dubbing: bool = True
    subtitle_langs: list[str] = Field(default_factory=lambda: ["en", "hi", "mr"])
    dub_target_langs: list[str] = Field(default_factory=lambda: ["hi"])
    run_vlm: bool = True
    run_search_index: bool = True
    run_highlights: bool = True
    run_transcode: bool = False
    use_cache: bool = True
    max_shots: int | None = Field(default=None, ge=1)
    quality_preset: Literal["fast", "balanced", "best"] = "balanced"
    subtitle_format: Literal["srt", "vtt", "both"] = "both"
    burn_subtitles: bool = False
    require_review: bool = True
    target_reel_duration_s: float | None = Field(default=None, gt=0.0)
    make_vertical: bool = True
    make_landscape: bool = True
    voice_gender: Literal["female", "male"] = "female"
    include_chapters: bool = True
    include_synopsis: bool = True
    include_tags: bool = True


class IngestExistingRequest(BaseModel):
    """Run any StreamSense Desk tool wizard on a video already present in the workspace library."""

    source_job_id: str
    video_id: str | None = None
    options: PipelineOptions = Field(default_factory=PipelineOptions)


class StageRecord(BaseModel):
    """Execution status, timing, cache flag, and artifacts for one pipeline stage."""

    name: str
    status: StageStatus
    elapsed_s: float = Field(default=0.0, ge=0.0)
    cached: bool = False
    error: str | None = None
    artifacts: dict[str, Any] = Field(default_factory=dict)


class PipelineManifest(BaseModel):
    """Full end-to-end artifacts and diagnostics produced for an ingested video."""

    job_id: str
    video_id: str
    input_path: str
    output_dir: str
    status: JobStatus
    tool_used: str = "full"
    media_info: MediaInfo | None = None
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    shots: list[Shot] = Field(default_factory=list)
    tracks_count: int = Field(default=0, ge=0)
    audio_events: list[AudioEventSegment] = Field(default_factory=list)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    subtitles: dict[str, str] = Field(default_factory=dict)
    dubbed_videos: dict[str, str] = Field(default_factory=dict)
    dubbed_audio_paths: dict[str, str] = Field(default_factory=dict)
    burned_video_path: str | None = None
    chapters_json_path: str | None = None
    synopsis_txt_path: str | None = None
    tags_csv_path: str | None = None
    summary: VideoSummaryResult | None = None
    tags: VideoMetadataTags | None = None
    highlights: HighlightReelResult | None = None
    hls_playlist_path: str | None = None
    duplicate_matches: list[DuplicateMatch] = Field(default_factory=list)
    review_items: list[ReviewItem] = Field(default_factory=list)
    total_elapsed_s: float = Field(default=0.0, ge=0.0)


class RebuildHighlightsRequest(BaseModel):
    """Employee clip editor request to rebuild highlights from chosen shots or a trim range."""

    shot_ids: list[int] | None = None
    custom_start_s: float | None = Field(default=None, ge=0.0)
    custom_end_s: float | None = Field(default=None, gt=0.0)
    make_vertical: bool = True
    render_debug: bool = True
    crossfade_s: float = Field(default=0.3, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _validate_trim(self) -> RebuildHighlightsRequest:
        if (
            self.custom_start_s is not None
            and self.custom_end_s is not None
            and self.custom_end_s <= self.custom_start_s
        ):
            raise ValueError("custom_end_s must be greater than custom_start_s")
        return self


class JobCreateResponse(BaseModel):
    """Response returned immediately when a video processing job is enqueued."""

    job_id: str
    video_id: str
    status: JobStatus
    created_at: str


class JobStatusResponse(BaseModel):
    """Current persisted state and stage progress of a queued or finished job."""

    job_id: str
    video_id: str
    status: JobStatus
    created_at: str
    updated_at: str
    error: str | None = None
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    manifest_path: str | None = None


class SearchQueryRequest(BaseModel):
    """Natural-language multimodal clip search payload."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    language: str | None = None
    genre: str | None = None


class HealthResponse(BaseModel):
    """Service readiness and runtime environment diagnostics."""

    status: str
    device: str
    cuda_available: bool
    ffmpeg_available: bool
    search_backend: str
    jobs_total: int = Field(ge=0)
