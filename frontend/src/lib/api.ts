export type JobStatus = "queued" | "running" | "done" | "partial" | "failed" | "cancelled";
export type StageStatus = "pending" | "running" | "done" | "failed" | "skipped";
export type ToolId = "sub" | "dub" | "reel" | "tags" | "find" | "check";
export type WizToolId = "sub" | "dub" | "reel" | "tags";
export type RoleId = "sub" | "loc" | "soc" | "arc";
export type QualityPreset = "fast" | "balanced" | "best";

export interface StageRecord {
  name: string;
  status: StageStatus;
  elapsed_s: number;
  cached: boolean;
  error?: string | null;
  artifacts?: Record<string, unknown>;
}

export interface JobStatusResponse {
  job_id: string;
  video_id: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  error?: string | null;
  stages: Record<string, StageRecord>;
  manifest_path?: string | null;
}

export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  ffmpeg_available: boolean;
  search_backend: string;
  jobs_total: number;
}

export interface Shot {
  shot_id: number;
  start_s: number;
  end_s: number;
  start_frame: number;
  end_frame: number;
  keyframe_path?: string | null;
}

export interface ShotHighlightScore {
  shot_id: number;
  start_s: number;
  end_s: number;
  motion: number;
  audio_energy: number;
  object_activity: number;
  speech_excitement: number;
  vlm_score: number;
  total_score: number;
  selected: boolean;
}

export interface HighlightReelResult {
  reel_path: string;
  vertical_reel_path?: string | null;
  debug_overlay_path?: string | null;
  total_duration_s: number;
  selected_shot_ids: number[];
  scores: ShotHighlightScore[];
}

export interface TranscriptSegment {
  start_s: number;
  end_s: number;
  text: string;
  lang: string;
  speaker?: string | null;
}

export interface ReviewItem {
  item_id: string;
  job_id: string;
  video_id: string;
  video_title: string;
  tool: "sub" | "dub" | "reel" | "tags" | "check";
  kind: "cue" | "dub" | "tag" | "dup";
  team: RoleId;
  subtitle_label: string;
  lang: string;
  cue_index?: number | null;
  timestamp_s: number;
  duration_s: number;
  text: string;
  reason: string;
  shot_id?: number | null;
  candidate_video_id?: string | null;
  similarity_score?: number | null;
  tag_name?: string | null;
  status: "pending" | "approved" | "removed" | "redo";
}

export interface PipelineManifest {
  job_id: string;
  video_id: string;
  input_path: string;
  output_dir: string;
  status: JobStatus;
  tool_used?: string;
  media_info?: {
    duration_s: number;
    width?: number | null;
    height?: number | null;
    fps?: number | null;
    video_codec?: string | null;
    audio_codec?: string | null;
  } | null;
  stages: Record<string, StageRecord>;
  shots: Shot[];
  tracks_count: number;
  transcript: TranscriptSegment[];
  subtitles: Record<string, string>;
  dubbed_videos: Record<string, string>;
  dubbed_audio_paths?: Record<string, string>;
  burned_video_path?: string | null;
  chapters_json_path?: string | null;
  synopsis_txt_path?: string | null;
  tags_csv_path?: string | null;
  summary?: {
    synopsis_en: string;
    synopsis_hi?: string;
    recap_bullets?: string[];
    scenes?: Array<{
      scene_id: number;
      title: string;
      start_s: number;
      end_s: number;
      summary: string;
    }>;
  } | null;
  tags?: {
    genres: string[];
    moods: string[];
    themes: string[];
    languages: string[];
    advisory?: string[];
  } | null;
  highlights?: HighlightReelResult | null;
  hls_playlist_path?: string | null;
  review_items?: ReviewItem[];
  total_elapsed_s: number;
}

export interface JobPreviewResponse {
  job_id: string;
  video_id: string;
  duration_s: number;
  width?: number | null;
  height?: number | null;
  input_size_bytes: number;
  proxy_size_bytes: number;
  shots: Shot[];
  transcript: TranscriptSegment[];
  subtitles_preview: Record<string, Array<{ start_s: number; end_s: number; text: string }>>;
  shot_scores: Array<{
    shot_id: number;
    start_s: number;
    end_s: number;
    total_score: number;
    selected: boolean;
  }>;
  selected_shot_ids: number[];
  chapters: Array<{ start_s: number; end_s: number; title: string }>;
  tags: Array<{ label: string; category: string; uncertain: boolean }>;
  logs: Array<{ t_s: number; msg: string; highlight?: boolean }>;
}

export interface LibraryItem {
  job_id: string;
  video_id: string;
  filename: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  tool_used: string;
  duration_s?: number | null;
  width?: number | null;
  height?: number | null;
  subtitle_langs: string[];
  dub_langs: string[];
  has_highlights: boolean;
  has_vertical_highlights: boolean;
  has_tags: boolean;
  has_burned_video: boolean;
  pending_reviews: number;
  has_thumbnail: boolean;
}

export interface SearchHit {
  point_id: string;
  video_id: string;
  shot_id: number;
  score: number;
  start_s: number;
  end_s: number;
  metadata: Record<string, unknown>;
}

export interface DuplicateMatch {
  candidate_video_id: string;
  audio_score: number;
  visual_phash_similarity: number;
  combined_score: number;
  is_duplicate: boolean;
}

export interface PipelineOptions {
  tool?: "full" | WizToolId;
  run_shots: boolean;
  run_vision: boolean;
  run_audio_ai: boolean;
  run_audio_separation: boolean;
  run_speech: boolean;
  run_dubbing: boolean;
  subtitle_langs?: string[];
  dub_target_langs?: string[];
  run_vlm: boolean;
  run_search_index: boolean;
  run_highlights: boolean;
  run_transcode: boolean;
  use_cache?: boolean;
  quality_preset?: QualityPreset;
  subtitle_format?: "srt" | "vtt" | "both";
  burn_subtitles?: boolean;
  require_review?: boolean;
  target_reel_duration_s?: number | null;
  make_vertical?: boolean;
  make_landscape?: boolean;
  voice_gender?: "female" | "male";
  include_chapters?: boolean;
  include_synopsis?: boolean;
  include_tags?: boolean;
}

export const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.trim() || "http://127.0.0.1:8000";

function clean(baseUrl: string): string {
  return baseUrl.replace(/\/$/, "");
}

function buildHeaders(apiKey?: string, extra?: Record<string, string>): HeadersInit {
  const h: Record<string, string> = { ...(extra || {}) };
  if (apiKey && apiKey.trim()) {
    h["X-API-Key"] = apiKey.trim();
  }
  return h;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(baseUrl: string): Promise<HealthResponse> {
  const res = await fetch(`${clean(baseUrl)}/health`, { cache: "no-store" });
  return handleJson<HealthResponse>(res);
}

export async function fetchLibrary(baseUrl: string): Promise<LibraryItem[]> {
  const res = await fetch(`${clean(baseUrl)}/library?limit=60`, { cache: "no-store" });
  return handleJson<LibraryItem[]>(res);
}

export async function listJobs(baseUrl: string): Promise<JobStatusResponse[]> {
  const res = await fetch(`${clean(baseUrl)}/jobs?limit=30`, { cache: "no-store" });
  return handleJson<JobStatusResponse[]>(res);
}

export async function getJob(baseUrl: string, jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${clean(baseUrl)}/jobs/${jobId}`, { cache: "no-store" });
  return handleJson<JobStatusResponse>(res);
}

export async function getJobPreview(baseUrl: string, jobId: string): Promise<JobPreviewResponse> {
  const res = await fetch(`${clean(baseUrl)}/jobs/${jobId}/preview`, { cache: "no-store" });
  return handleJson<JobPreviewResponse>(res);
}

export async function cancelJob(
  baseUrl: string,
  jobId: string,
  apiKey?: string
): Promise<JobStatusResponse> {
  const res = await fetch(`${clean(baseUrl)}/jobs/${jobId}/cancel`, {
    method: "POST",
    headers: buildHeaders(apiKey),
  });
  return handleJson<JobStatusResponse>(res);
}

export async function ingestVideo(
  baseUrl: string,
  file: File,
  options: PipelineOptions,
  apiKey?: string,
  videoId?: string
): Promise<{ job_id: string; video_id: string; status: JobStatus; created_at: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("options_json", JSON.stringify(options));
  if (videoId && videoId.trim()) {
    form.append("video_id", videoId.trim());
  }
  const res = await fetch(`${clean(baseUrl)}/videos/ingest`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: form,
  });
  return handleJson(res);
}

export async function runFromLibrary(
  baseUrl: string,
  sourceJobId: string,
  options: PipelineOptions,
  apiKey?: string,
  videoId?: string
): Promise<{ job_id: string; video_id: string; status: JobStatus; created_at: string }> {
  const res = await fetch(`${clean(baseUrl)}/jobs/from-library`, {
    method: "POST",
    headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      source_job_id: sourceJobId,
      video_id: videoId || null,
      options,
    }),
  });
  return handleJson(res);
}

export async function getManifest(baseUrl: string, jobId: string): Promise<PipelineManifest> {
  const res = await fetch(`${clean(baseUrl)}/videos/${jobId}/manifest`, { cache: "no-store" });
  return handleJson<PipelineManifest>(res);
}

export async function getReviewQueue(baseUrl: string): Promise<ReviewItem[]> {
  const res = await fetch(`${clean(baseUrl)}/review`, { cache: "no-store" });
  return handleJson<ReviewItem[]>(res);
}

export async function actOnReviewItem(
  baseUrl: string,
  jobId: string,
  itemId: string,
  action: "approve" | "redo" | "remove" | "duplicate" | "keep_both" | "skip",
  editedText?: string,
  apiKey?: string
): Promise<ReviewItem> {
  const res = await fetch(
    `${clean(baseUrl)}/review/${encodeURIComponent(jobId)}/${encodeURIComponent(itemId)}`,
    {
      method: "POST",
      headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
      body: JSON.stringify({
        action,
        edited_text: editedText ?? null,
      }),
    }
  );
  return handleJson<ReviewItem>(res);
}

export async function rebuildHighlights(
  baseUrl: string,
  jobId: string,
  payload: {
    shot_ids?: number[];
    custom_start_s?: number;
    custom_end_s?: number;
    make_vertical?: boolean;
    render_debug?: boolean;
    crossfade_s?: number;
  },
  apiKey?: string
): Promise<HighlightReelResult> {
  const res = await fetch(`${clean(baseUrl)}/videos/${jobId}/highlights/rebuild`, {
    method: "POST",
    headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return handleJson<HighlightReelResult>(res);
}

export async function searchClips(
  baseUrl: string,
  query: string,
  topK: number,
  apiKey?: string
): Promise<SearchHit[]> {
  const res = await fetch(`${clean(baseUrl)}/search`, {
    method: "POST",
    headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify({ query, top_k: topK }),
  });
  return handleJson<SearchHit[]>(res);
}

export async function checkDuplicateFile(
  baseUrl: string,
  file: File,
  apiKey?: string
): Promise<DuplicateMatch[]> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${clean(baseUrl)}/duplicates/check`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: form,
  });
  return handleJson<DuplicateMatch[]>(res);
}

export const mediaUrls = {
  thumbnail: (base: string, jobId: string) => `${clean(base)}/videos/${jobId}/thumbnail`,
  shotFrame: (base: string, jobId: string, shotId: number) =>
    `${clean(base)}/videos/${jobId}/shots/${shotId}/frame`,
  source: (base: string, jobId: string) => `${clean(base)}/videos/${jobId}/source`,
  subtitle: (base: string, jobId: string, lang: string, fmt: "srt" | "vtt" = "srt") =>
    `${clean(base)}/videos/${jobId}/subtitles/${lang}?fmt=${fmt}`,
  highlights: (base: string, jobId: string, variant: "landscape" | "vertical" | "debug") =>
    `${clean(base)}/videos/${jobId}/highlights?variant=${variant}`,
  dubbed: (base: string, jobId: string, lang: string) =>
    `${clean(base)}/videos/${jobId}/dubbed/${lang}`,
  hls: (base: string, jobId: string) => `${clean(base)}/videos/${jobId}/hls/master.m3u8`,
  artifact: (base: string, jobId: string, kind: string) =>
    `${clean(base)}/videos/${jobId}/artifacts/${kind}`,
};
