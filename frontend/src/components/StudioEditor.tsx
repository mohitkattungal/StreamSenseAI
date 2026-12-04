"use client";

import {
  CheckCircle2,
  Clock,
  Download,
  Film,
  Loader2,
  Scissors,
  Smartphone,
  Sparkles,
  StopCircle,
  Subtitles,
  Tag,
  XCircle,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  JobStatusResponse,
  PipelineManifest,
  rebuildHighlights,
} from "@/lib/api";
import { SubtitleTrack, VideoPlayer } from "./VideoPlayer";

interface StudioEditorProps {
  apiUrl: string;
  apiKey: string;
  job: JobStatusResponse;
  manifest: PipelineManifest | null;
  onCancelJob: (jobId: string) => Promise<void>;
  onManifestUpdated: () => Promise<void>;
}

type PlayerMode = "edited" | "original" | "debug" | "dubbed_hi" | "hls";
type EditorMode = "shots" | "trim";

const LANG_NAMES: Record<string, string> = {
  en: "English",
  hi: "Hindi",
  mr: "Marathi",
};

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function stageBadge(status: string) {
  switch (status) {
    case "done":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    case "running":
      return "bg-blue-500/15 text-blue-300 border-blue-500/30 animate-pulse";
    case "failed":
      return "bg-rose-500/15 text-rose-300 border-rose-500/30";
    case "skipped":
      return "bg-slate-700/40 text-slate-400 border-slate-700";
    default:
      return "bg-slate-800 text-slate-400 border-slate-700";
  }
}

export function StudioEditor({
  apiUrl,
  apiKey,
  job,
  manifest,
  onCancelJob,
  onManifestUpdated,
}: StudioEditorProps) {
  const base = apiUrl.replace(/\/$/, "");
  const isActive = job.status === "queued" || job.status === "running";

  const [playerMode, setPlayerMode] = useState<PlayerMode>("edited");
  const [captionLang, setCaptionLang] = useState<string>("off");
  const [seekTo, setSeekTo] = useState<{ time: number; seq: number } | null>(null);
  const [mediaVersion, setMediaVersion] = useState<number>(Date.now());

  const [editorMode, setEditorMode] = useState<EditorMode>("shots");
  const [selectedShots, setSelectedShots] = useState<number[]>([]);
  const [trimStart, setTrimStart] = useState<number>(0);
  const [trimEnd, setTrimEnd] = useState<number>(3);
  const [makeVertical, setMakeVertical] = useState<boolean>(true);
  const [rebuilding, setRebuilding] = useState<boolean>(false);
  const [editorMsg, setEditorMsg] = useState<string | null>(null);
  const [editorErr, setEditorErr] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState<boolean>(false);

  useEffect(() => {
    if (!manifest) return;
    if (manifest.highlights?.selected_shot_ids?.length) {
      setSelectedShots(manifest.highlights.selected_shot_ids);
    } else if (manifest.shots?.length) {
      setSelectedShots(manifest.shots.map((s) => s.shot_id));
    }
    const dur = manifest.media_info?.duration_s || 6.0;
    setTrimStart(0);
    setTrimEnd(Number(Math.min(dur, Math.max(1.5, dur * 0.6)).toFixed(1)));
    if (!manifest.highlights?.reel_path) {
      setPlayerMode("original");
    } else {
      setPlayerMode("edited");
    }
    setMediaVersion(Date.now());
  }, [manifest?.job_id, manifest?.total_elapsed_s]);

  const subtitleTracks: SubtitleTrack[] = useMemo(() => {
    if (!manifest?.subtitles) return [];
    return Object.keys(manifest.subtitles).map((lang) => ({
      lang,
      label: LANG_NAMES[lang] || lang.toUpperCase(),
      src: `${base}/videos/${job.job_id}/subtitles/${lang}?fmt=vtt&v=${mediaVersion}`,
    }));
  }, [manifest?.subtitles, base, job.job_id, mediaVersion]);

  const hasEdited = Boolean(manifest?.highlights?.reel_path);
  const hasVertical = Boolean(manifest?.highlights?.vertical_reel_path);
  const hasDebug = Boolean(manifest?.highlights?.debug_overlay_path);
  const hasDubHi = Boolean(manifest?.dubbed_videos?.hi);
  const hasHls = Boolean(manifest?.hls_playlist_path);

  const mainVideoSrc = useMemo(() => {
    switch (playerMode) {
      case "edited":
        return `${base}/videos/${job.job_id}/highlights?variant=landscape&v=${mediaVersion}`;
      case "debug":
        return `${base}/videos/${job.job_id}/highlights?variant=debug&v=${mediaVersion}`;
      case "dubbed_hi":
        return `${base}/videos/${job.job_id}/dubbed/hi?v=${mediaVersion}`;
      case "hls":
        return `${base}/videos/${job.job_id}/hls/playlist.m3u8?v=${mediaVersion}`;
      case "original":
      default:
        return `${base}/videos/${job.job_id}/source?v=${mediaVersion}`;
    }
  }, [playerMode, base, job.job_id, mediaVersion]);

  const scoreByShot = useMemo(() => {
    const map = new Map<number, number>();
    manifest?.highlights?.scores?.forEach((sc) => map.set(sc.shot_id, sc.total_score));
    return map;
  }, [manifest?.highlights?.scores]);

  async function handleCancel() {
    setCancelling(true);
    try {
      await onCancelJob(job.job_id);
    } finally {
      setCancelling(false);
    }
  }

  function toggleShot(id: number) {
    setSelectedShots((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].sort((a, b) => a - b)
    );
  }

  async function handleRebuild() {
    setRebuilding(true);
    setEditorErr(null);
    setEditorMsg(null);
    try {
      const payload =
        editorMode === "trim"
          ? {
              custom_start_s: trimStart,
              custom_end_s: trimEnd,
              make_vertical: makeVertical,
              render_debug: true,
              crossfade_s: 0.0,
            }
          : {
              shot_ids: selectedShots,
              make_vertical: makeVertical,
              render_debug: true,
              crossfade_s: 0.3,
            };
      const res = await rebuildHighlights(base, job.job_id, payload, apiKey);
      setMediaVersion(Date.now());
      setPlayerMode("edited");
      setEditorMsg(
        `New edited video ready (${res.total_duration_s.toFixed(2)}s, ${res.selected_shot_ids.length} clip${res.selected_shot_ids.length === 1 ? "" : "s"}).`
      );
      await onManifestUpdated();
    } catch (err) {
      setEditorErr(err instanceof Error ? err.message : "Failed to rebuild video");
    } finally {
      setRebuilding(false);
    }
  }

  const maxDur = manifest?.media_info?.duration_s || 10.0;

  return (
    <div className="space-y-5">
      {/* Top Job Status & Cancel Bar */}
      <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{job.video_id}</h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase border ${
                job.status === "done"
                  ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                  : job.status === "cancelled"
                    ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
                    : job.status === "failed"
                      ? "bg-rose-500/15 text-rose-300 border-rose-500/30"
                      : "bg-blue-500/15 text-blue-300 border-blue-500/30"
              }`}
            >
              {job.status}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Job ID: <code className="text-slate-300">{job.job_id}</code>
            {manifest?.media_info && (
              <>
                {" "}
                • {manifest.media_info.width}×{manifest.media_info.height} •{" "}
                {manifest.media_info.duration_s.toFixed(1)}s • Processed in{" "}
                {manifest.total_elapsed_s.toFixed(1)}s
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {isActive && (
            <button
              onClick={handleCancel}
              disabled={cancelling}
              className="inline-flex items-center gap-2 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition"
            >
              {cancelling ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <StopCircle className="w-4 h-4" />
              )}
              Cancel Task
            </button>
          )}
        </div>
      </div>

      {/* Live Stage Pipeline Progress Pills */}
      {Object.keys(job.stages || {}).length > 0 && (
        <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-3.5">
          <p className="text-xs font-medium text-slate-400 mb-2.5">Pipeline Stages</p>
          <div className="flex flex-wrap gap-2">
            {Object.values(job.stages).map((st) => (
              <div
                key={st.name}
                title={st.error || undefined}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${stageBadge(
                  st.status
                )}`}
              >
                {st.status === "done" && <CheckCircle2 className="w-3.5 h-3.5" />}
                {st.status === "running" && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                {st.status === "failed" && <XCircle className="w-3.5 h-3.5" />}
                <span>{st.name}</span>
                {st.elapsed_s > 0 && (
                  <span className="opacity-70">{st.elapsed_s.toFixed(1)}s</span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Pending / Running Helper State */}
      {isActive && !manifest && (
        <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 p-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Loader2 className="w-6 h-6 text-blue-400 animate-spin shrink-0" />
            <div>
              <p className="text-sm font-semibold text-blue-200">
                Processing your video on CPU/GPU...
              </p>
              <p className="text-xs text-blue-300/80 mt-0.5">
                You can preview the original uploaded video below or click{" "}
                <strong>Cancel Task</strong> above to stop after the current stage.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Video Showcase: Left Widescreen Switcher + Right 9:16 Vertical Phone Preview */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-8 space-y-3">
          {/* Clean View Switcher & Caption Control */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#232a3b] bg-[#111520] p-2.5">
            <div className="flex flex-wrap gap-1.5">
              {hasEdited && (
                <button
                  onClick={() => setPlayerMode("edited")}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    playerMode === "edited"
                      ? "bg-blue-600 text-white"
                      : "bg-[#1a2030] text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Edited Reel (16:9)
                </button>
              )}
              <button
                onClick={() => setPlayerMode("original")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  playerMode === "original"
                    ? "bg-blue-600 text-white"
                    : "bg-[#1a2030] text-slate-300 hover:bg-slate-800"
                }`}
              >
                <Film className="w-3.5 h-3.5" />
                Original Video
              </button>
              {hasDebug && (
                <button
                  onClick={() => setPlayerMode("debug")}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    playerMode === "debug"
                      ? "bg-blue-600 text-white"
                      : "bg-[#1a2030] text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  AI Score Overlay
                </button>
              )}
              {hasDubHi && (
                <button
                  onClick={() => setPlayerMode("dubbed_hi")}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    playerMode === "dubbed_hi"
                      ? "bg-blue-600 text-white"
                      : "bg-[#1a2030] text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  Hindi Dubbed
                </button>
              )}
              {hasHls && (
                <button
                  onClick={() => setPlayerMode("hls")}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    playerMode === "hls"
                      ? "bg-blue-600 text-white"
                      : "bg-[#1a2030] text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  HLS Adaptive
                </button>
              )}
            </div>

            {subtitleTracks.length > 0 && (
              <div className="flex items-center gap-2">
                <Subtitles className="w-4 h-4 text-slate-400" />
                <select
                  value={captionLang}
                  onChange={(e) => setCaptionLang(e.target.value)}
                  className="rounded-lg border border-[#283146] bg-[#0e121b] px-2.5 py-1 text-xs text-slate-200 focus:outline-none focus:border-blue-500"
                >
                  <option value="off">Captions: Off</option>
                  {subtitleTracks.map((tr) => (
                    <option key={tr.lang} value={tr.lang}>
                      Captions: {tr.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          <VideoPlayer
            src={mainVideoSrc}
            isHls={playerMode === "hls"}
            title={
              playerMode === "edited"
                ? `AI-Edited Highlight Reel (${manifest?.highlights?.total_duration_s?.toFixed(1) ?? "?"}s)`
                : playerMode === "original"
                  ? "Original Uploaded Source Video"
                  : playerMode === "debug"
                    ? "AI 5-Signal Debug Overlay"
                    : playerMode === "dubbed_hi"
                      ? "Hindi Dubbed Video"
                      : "Adaptive HLS Stream (hls.js)"
            }
            tracks={playerMode === "original" || playerMode === "hls" ? subtitleTracks : []}
            activeCaptionLang={captionLang}
            seekTo={seekTo}
            downloadHref={playerMode === "hls" ? undefined : mainVideoSrc}
            downloadLabel="Download MP4"
          />
        </div>

        {/* 9:16 Vertical Phone Preview */}
        <div className="xl:col-span-4">
          {hasVertical ? (
            <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-3.5 h-full flex flex-col">
              <div className="flex items-center justify-between mb-2.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200 uppercase">
                  <Smartphone className="w-4 h-4 text-emerald-400" />
                  9:16 Mobile Reel (Auto-Reframed)
                </div>
                <a
                  href={`${base}/videos/${job.job_id}/highlights?variant=vertical&v=${mediaVersion}`}
                  download
                  className="inline-flex items-center gap-1 rounded-md bg-slate-800 hover:bg-slate-700 px-2 py-1 text-[11px] font-medium text-slate-200"
                >
                  <Download className="w-3 h-3" />
                  Save
                </a>
              </div>
              <div className="mx-auto w-full max-w-[235px] rounded-[24px] border-4 border-slate-800 bg-black overflow-hidden shadow-xl">
                <video
                  key={`${job.job_id}-vert-${mediaVersion}`}
                  src={`${base}/videos/${job.job_id}/highlights?variant=vertical&v=${mediaVersion}`}
                  controls
                  playsInline
                  className="aspect-[9/16] w-full object-cover"
                />
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-[#232a3b] bg-[#111520]/50 p-6 h-full flex flex-col items-center justify-center text-center text-xs text-slate-500">
              <Smartphone className="w-7 h-7 mb-2 text-slate-600" />
              <p className="font-medium text-slate-400">9:16 Vertical Preview</p>
              <p className="mt-1">
                Generated automatically once the highlights stage completes.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Interactive Employee Clip Editor */}
      {manifest && (manifest.shots.length > 0 || maxDur > 0) && (
        <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Scissors className="w-4 h-4 text-blue-400" />
                Employee Clip Editor — Customize Your Edited Video
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Pick which detected shots to include or trim a custom time range, then rebuild the
                16:9 & 9:16 edited video.
              </p>
            </div>

            <div className="flex items-center gap-1.5 bg-[#0e121b] border border-[#232a3b] rounded-lg p-1">
              <button
                onClick={() => setEditorMode("shots")}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  editorMode === "shots" ? "bg-blue-600 text-white" : "text-slate-400"
                }`}
              >
                Select Shots ({manifest.shots.length})
              </button>
              <button
                onClick={() => setEditorMode("trim")}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  editorMode === "trim" ? "bg-blue-600 text-white" : "text-slate-400"
                }`}
              >
                Custom Trim Cut
              </button>
            </div>
          </div>

          {editorMode === "shots" ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 max-h-60 overflow-y-auto pr-1">
              {manifest.shots.map((s) => {
                const checked = selectedShots.includes(s.shot_id);
                const sc = scoreByShot.get(s.shot_id);
                return (
                  <div
                    key={s.shot_id}
                    className={`rounded-lg border p-2.5 flex items-center justify-between gap-2 transition ${
                      checked
                        ? "border-blue-500/50 bg-blue-500/10"
                        : "border-[#232a3b] bg-[#0e121b] opacity-75"
                    }`}
                  >
                    <label className="flex items-center gap-2.5 cursor-pointer flex-1 min-w-0">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleShot(s.shot_id)}
                        className="rounded border-slate-600 bg-slate-800 text-blue-500"
                      />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-200">
                          Shot #{s.shot_id}
                        </div>
                        <div className="text-[11px] text-slate-400">
                          {fmtTime(s.start_s)} – {fmtTime(s.end_s)}
                          {sc !== undefined && ` • AI ${(sc * 100).toFixed(0)}%`}
                        </div>
                      </div>
                    </label>
                    <button
                      onClick={() => {
                        setPlayerMode("original");
                        setSeekTo({ time: s.start_s, seq: Date.now() });
                      }}
                      className="rounded-md bg-slate-800 hover:bg-slate-700 px-2 py-1 text-[11px] font-medium text-slate-200 shrink-0"
                    >
                      Jump
                    </button>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 bg-[#0e121b] border border-[#232a3b] rounded-lg p-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">
                  Start Time (seconds) — max {maxDur.toFixed(1)}s
                </label>
                <input
                  type="number"
                  min={0}
                  max={Math.max(0.5, trimEnd - 0.5)}
                  step={0.5}
                  value={trimStart}
                  onChange={(e) => setTrimStart(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#283146] bg-[#141a26] px-3 py-1.5 text-sm text-white"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">
                  End Time (seconds) — max {maxDur.toFixed(1)}s
                </label>
                <input
                  type="number"
                  min={trimStart + 0.5}
                  max={maxDur}
                  step={0.5}
                  value={trimEnd}
                  onChange={(e) => setTrimEnd(Number(e.target.value))}
                  className="w-full rounded-lg border border-[#283146] bg-[#141a26] px-3 py-1.5 text-sm text-white"
                />
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={makeVertical}
                onChange={(e) => setMakeVertical(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-blue-500"
              />
              Also auto-generate 9:16 Vertical Phone Reel
            </label>

            <button
              onClick={handleRebuild}
              disabled={rebuilding || (editorMode === "shots" && selectedShots.length === 0)}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white transition"
            >
              {rebuilding ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Scissors className="w-4 h-4" />
              )}
              {rebuilding ? "Rebuilding Edited Video..." : "Rebuild Edited Video"}
            </button>
          </div>

          {editorMsg && (
            <div className="rounded-lg bg-emerald-500/15 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-200">
              {editorMsg}
            </div>
          )}
          {editorErr && (
            <div className="rounded-lg bg-rose-500/15 border border-rose-500/30 px-3 py-2 text-xs text-rose-200">
              {editorErr}
            </div>
          )}
        </div>
      )}

      {/* Summary, Tags, Subtitles & Clickable Transcript */}
      {manifest && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* Summary & Subtitles */}
          <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 space-y-4">
            {manifest.summary && (
              <div className="space-y-2">
                <h3 className="text-sm font-semibold text-white">AI Summary & Hindi Recap</h3>
                <p className="text-xs leading-relaxed text-slate-300">
                  {manifest.summary.synopsis_en}
                </p>
                <div className="rounded-lg bg-[#0e121b] border border-[#232a3b] p-2.5 text-xs text-slate-200">
                  <span className="font-semibold text-amber-300">Hindi Recap: </span>
                  {manifest.summary.recap_hi}
                </div>
              </div>
            )}

            {manifest.tags && (
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                  <Tag className="w-3.5 h-3.5 text-blue-400" />
                  OTT Metadata Tags
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    ...manifest.tags.genres,
                    ...manifest.tags.moods,
                    ...manifest.tags.themes,
                    ...manifest.tags.keywords,
                  ].map((t, idx) => (
                    <span
                      key={`${t}-${idx}`}
                      className="rounded-md bg-[#1a2030] border border-[#283146] px-2 py-0.5 text-[11px] text-slate-300"
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {Object.keys(manifest.subtitles || {}).length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-300">Download Subtitles</div>
                <div className="flex flex-wrap gap-2">
                  {Object.keys(manifest.subtitles).map((lang) => (
                    <div key={lang} className="inline-flex rounded-lg overflow-hidden border border-[#283146]">
                      <a
                        href={`${base}/videos/${job.job_id}/subtitles/${lang}?fmt=srt`}
                        download={`${job.job_id}_${lang}.srt`}
                        className="bg-[#1a2030] hover:bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200"
                      >
                        {lang.toUpperCase()} .SRT
                      </a>
                      <a
                        href={`${base}/videos/${job.job_id}/subtitles/${lang}?fmt=vtt`}
                        download={`${job.job_id}_${lang}.vtt`}
                        className="bg-[#121724] hover:bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-300 border-l border-[#283146]"
                      >
                        .VTT
                      </a>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Clickable Transcript */}
          <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 flex flex-col">
            <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
              <Clock className="w-4 h-4 text-emerald-400" />
              Interactive Transcript (Click any line to jump)
            </h3>
            {manifest.transcript?.length ? (
              <div className="space-y-1.5 max-h-72 overflow-y-auto pr-1">
                {manifest.transcript.map((seg, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setPlayerMode("original");
                      setSeekTo({ time: seg.start_s, seq: Date.now() });
                    }}
                    className="w-full text-left rounded-lg border border-transparent hover:border-[#283146] hover:bg-[#171d2c] px-2.5 py-2 transition flex items-start gap-2.5"
                  >
                    <span className="rounded bg-blue-500/15 text-blue-300 px-1.5 py-0.5 text-[11px] font-mono shrink-0">
                      {fmtTime(seg.start_s)}
                    </span>
                    <span className="text-xs text-slate-200 leading-relaxed">
                      {seg.speaker && (
                        <strong className="text-amber-300 mr-1.5">[{seg.speaker}]</strong>
                      )}
                      {seg.text}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500 py-8 text-center">
                No spoken segments detected in this clip (or speech stage was skipped).
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
