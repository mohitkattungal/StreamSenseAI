export type JobStatus = "queued" | "running" | "done" | "partial" | "failed" | "cancelled";
export type StageStatus = "pending" | "running" | "done" | "failed" | "skipped";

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

export interface PipelineManifest {
  job_id: string;
  video_id: string;
  input_path: string;
  output_dir: string;
  status: JobStatus;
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
  summary?: {
    synopsis_en: string;
    recap_en: string;
    recap_hi: string;
    chapters: Array<{ chapter_id: number; timestamp: string; title: string; start_s: number }>;
  } | null;
  tags?: {
    genres: string[];
    moods: string[];
    themes: string[];
    languages: string[];
    keywords: string[];
  } | null;
  highlights?: HighlightReelResult | null;
  hls_playlist_path?: string | null;
  total_elapsed_s: number;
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
  run_vision: boolean;
  run_audio_separation: boolean;
  run_speech: boolean;
  run_dubbing: boolean;
  run_vlm: boolean;
  run_search_index: boolean;
  run_highlights: boolean;
  run_transcode: boolean;
}

export const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.trim() || "http://127.0.0.1:8000";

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
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/health`, { cache: "no-store" });
  return handleJson<HealthResponse>(res);
}

export async function fetchMetrics(baseUrl: string): Promise<Record<string, unknown>> {
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/metrics`, { cache: "no-store" });
  return handleJson<Record<string, unknown>>(res);
}

export async function listJobs(baseUrl: string): Promise<JobStatusResponse[]> {
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/jobs?limit=30`, { cache: "no-store" });
  return handleJson<JobStatusResponse[]>(res);
}

export async function getJob(baseUrl: string, jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/jobs/${jobId}`, { cache: "no-store" });
  return handleJson<JobStatusResponse>(res);
}

export async function cancelJob(
  baseUrl: string,
  jobId: string,
  apiKey?: string
): Promise<JobStatusResponse> {
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/jobs/${jobId}/cancel`, {
    method: "POST",
    headers: buildHeaders(apiKey),
  });
  return handleJson<JobStatusResponse>(res);
}

export async function ingestVideo(
  baseUrl: string,
  file: File,
  options: PipelineOptions,
  apiKey?: string
): Promise<{ job_id: string; video_id: string; status: JobStatus; created_at: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("options_json", JSON.stringify(options));
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/videos/ingest`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: form,
  });
  return handleJson(res);
}

export async function getManifest(baseUrl: string, jobId: string): Promise<PipelineManifest> {
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/videos/${jobId}/manifest`, {
    cache: "no-store",
  });
  return handleJson<PipelineManifest>(res);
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
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/videos/${jobId}/highlights/rebuild`, {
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
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/search`, {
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
  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/duplicates/check`, {
    method: "POST",
    headers: buildHeaders(apiKey),
    body: form,
  });
  return handleJson<DuplicateMatch[]>(res);
}
