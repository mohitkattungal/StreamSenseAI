"use client";

import { Download, Film, Scissors, Smartphone, Sparkles, StopCircle, Subtitles } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  type JobPreviewResponse,
  type JobStatusResponse,
  type PipelineManifest,
  type ToolId,
  mediaUrls,
  rebuildHighlights,
} from "@/lib/api";
import { STAGE_LABELS, TOOLS, fmtClock } from "@/lib/desk";
import { RealThumbnail } from "./DeskMedia";
import { type SubtitleTrack, VideoPlayer } from "./VideoPlayer";

interface ActiveJobViewProps {
  apiUrl: string;
  apiKey: string;
  job: JobStatusResponse | null;
  preview: JobPreviewResponse | null;
  manifest: PipelineManifest | null;
  onCancelJob: (jobId: string) => Promise<void>;
  onManifestUpdated: () => Promise<void>;
  onNavigate: (page: string) => void;
  onToast: (msg: string) => void;
}

type PlayerTab = "original" | "landscape" | "vertical" | "burned" | "dubbed" | "hls";

export function ActiveJobView({
  apiUrl,
  apiKey,
  job,
  preview,
  manifest,
  onCancelJob,
  onManifestUpdated,
  onNavigate,
  onToast,
}: ActiveJobViewProps) {
  const [cancelling, setCancelling] = useState(false);
  const [playerTab, setPlayerTab] = useState<PlayerTab>("original");
  const [activeDubLang, setActiveDubLang] = useState<string>("hi");
  const [captionLang, setCaptionLang] = useState<string>("off");
  const [seekTo, setSeekTo] = useState<{ time: number; seq: number } | null>(null);
  const [mediaVersion, setMediaVersion] = useState<number>(Date.now());

  const [editorMode, setEditorMode] = useState<"shots" | "trim">("shots");
  const [selectedShots, setSelectedShots] = useState<number[]>([]);
  const [trimStart, setTrimStart] = useState<number>(0);
  const [trimEnd, setTrimEnd] = useState<number>(4);
  const [makeVertical, setMakeVertical] = useState<boolean>(true);
  const [rebuilding, setRebuilding] = useState<boolean>(false);

  useEffect(() => {
    if (!manifest) return;
    if (manifest.highlights?.selected_shot_ids?.length) {
      setSelectedShots(manifest.highlights.selected_shot_ids);
    } else if (manifest.shots?.length) {
      setSelectedShots(manifest.shots.map((s) => s.shot_id));
    }
    const dur = manifest.media_info?.duration_s || 6;
    setTrimStart(0);
    setTrimEnd(Number(Math.min(dur, Math.max(1.0, dur * 0.6)).toFixed(1)));
    const firstDub = Object.keys(manifest.dubbed_videos || {})[0];
    if (firstDub) setActiveDubLang(firstDub);

    if (manifest.tool_used === "reel" && manifest.highlights?.reel_path) {
      setPlayerTab("landscape");
    } else if (manifest.tool_used === "dub" && firstDub) {
      setPlayerTab("dubbed");
    } else if (manifest.burned_video_path) {
      setPlayerTab("burned");
    } else {
      setPlayerTab("original");
    }
  }, [manifest]);

  if (!job) {
    return (
      <div className="card pad empty">
        <h2>No job active</h2>
        <p className="mu">Pick a task from Home or open a completed job from Video library.</p>
        <button type="button" className="btn dark" style={{ marginTop: 12 }} onClick={() => onNavigate("home")}>
          Back to Home
        </button>
      </div>
    );
  }

  const toolKey = (manifest?.tool_used && manifest.tool_used in TOOLS
    ? manifest.tool_used
    : "sub") as ToolId;
  const toolMeta = TOOLS[toolKey];
  const isRunning = job.status === "queued" || job.status === "running";
  const isFinished = !isRunning;

  const visibleStages = Object.entries(job.stages || {}).filter(
    ([, rec]) => rec.status !== "skipped"
  );
  const orderedStageKeys = visibleStages.length
    ? visibleStages.map(([k]) => k)
    : ["ingest", "speech"];
  const doneCount = orderedStageKeys.filter(
    (k) => job.stages[k]?.status === "done"
  ).length;
  const pct = isFinished
    ? job.status === "done" || job.status === "partial"
      ? 100
      : Math.round((doneCount / Math.max(1, orderedStageKeys.length)) * 100)
    : Math.max(8, Math.round((doneCount / Math.max(1, orderedStageKeys.length)) * 100));

  const currentStageEntry = orderedStageKeys.find(
    (k) => job.stages[k]?.status === "running"
  ) || orderedStageKeys[Math.min(doneCount, orderedStageKeys.length - 1)];

  const createdMs = Date.parse(job.created_at) || Date.now();
  const updatedMs = Date.parse(job.updated_at) || Date.now();
  const elapsedSec = manifest
    ? Math.round(manifest.total_elapsed_s)
    : Math.max(1, Math.round(((isRunning ? Date.now() : updatedMs) - createdMs) / 1000));

  const tracks: SubtitleTrack[] = useMemo(() => {
    if (!manifest) return [];
    return Object.keys(manifest.subtitles || {}).map((lang) => ({
      lang,
      label: lang.toUpperCase(),
      src: `${mediaUrls.subtitle(apiUrl, job.job_id, lang, "vtt")}&v=${mediaVersion}`,
    }));
  }, [apiUrl, job.job_id, manifest, mediaVersion]);

  const dubLangs = Object.keys(manifest?.dubbed_videos || {});
  const subLangs = Object.keys(manifest?.subtitles || {});
  const pendingReviewCount = (manifest?.review_items || []).filter(
    (r) => r.status === "pending" || r.status === "redo"
  ).length;

  const handleRebuild = async (mode: "shots" | "trim") => {
    setRebuilding(true);
    try {
      await rebuildHighlights(
        apiUrl,
        job.job_id,
        mode === "shots"
          ? { shot_ids: selectedShots, make_vertical: makeVertical, render_debug: false }
          : {
              custom_start_s: trimStart,
              custom_end_s: trimEnd,
              make_vertical: makeVertical,
              render_debug: false,
            },
        apiKey
      );
      setMediaVersion(Date.now());
      await onManifestUpdated();
      setPlayerTab("landscape");
      onToast("Updated highlight clip built cleanly.");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed to rebuild clip");
    } finally {
      setRebuilding(false);
    }
  };

  // Determine downloadable files list directly from manifest artifacts
  const files: Array<{ name: string; desc: string; ext: string; href: string }> = [];
  if (manifest) {
    for (const lang of Object.keys(manifest.subtitles || {})) {
      files.push({
        name: `${manifest.video_id}.${lang}.srt`,
        desc: `SRT subtitle file (${lang.toUpperCase()})`,
        ext: "SRT",
        href: mediaUrls.subtitle(apiUrl, job.job_id, lang, "srt"),
      });
      files.push({
        name: `${manifest.video_id}.${lang}.vtt`,
        desc: `WebVTT player subtitle file (${lang.toUpperCase()})`,
        ext: "VTT",
        href: mediaUrls.subtitle(apiUrl, job.job_id, lang, "vtt"),
      });
    }
    if (manifest.burned_video_path) {
      files.push({
        name: `${manifest.video_id}_burned_captions.mp4`,
        desc: "Video with hard-burned captions",
        ext: "MP4",
        href: mediaUrls.artifact(apiUrl, job.job_id, "burned"),
      });
    }
    for (const lang of dubLangs) {
      files.push({
        name: `${manifest.video_id}_dubbed_${lang}.mp4`,
        desc: `Video with extra ${lang.toUpperCase()} audio track`,
        ext: "MP4",
        href: mediaUrls.dubbed(apiUrl, job.job_id, lang),
      });
    }
    for (const lang of Object.keys(manifest.dubbed_audio_paths || {})) {
      files.push({
        name: `${manifest.video_id}_voice_${lang}.wav`,
        desc: `Dubbed ${lang.toUpperCase()} audio mix (WAV)`,
        ext: "WAV",
        href: mediaUrls.artifact(apiUrl, job.job_id, `dub_audio_${lang}`),
      });
    }
    if (manifest.highlights?.reel_path) {
      files.push({
        name: `${manifest.video_id}_reel_16x9.mp4`,
        desc: "Landscape highlight reel (16:9)",
        ext: "MP4",
        href: mediaUrls.highlights(apiUrl, job.job_id, "landscape"),
      });
    }
    if (manifest.highlights?.vertical_reel_path) {
      files.push({
        name: `${manifest.video_id}_reel_9x16.mp4`,
        desc: "Vertical highlight reel for phones (9:16)",
        ext: "MP4",
        href: mediaUrls.highlights(apiUrl, job.job_id, "vertical"),
      });
    }
    if (manifest.chapters_json_path) {
      files.push({
        name: `${manifest.video_id}_chapters.json`,
        desc: "Chapter list and timestamps",
        ext: "JSON",
        href: mediaUrls.artifact(apiUrl, job.job_id, "chapters_json"),
      });
    }
    if (manifest.synopsis_txt_path) {
      files.push({
        name: `${manifest.video_id}_synopsis.txt`,
        desc: "Synopsis in English and Hindi",
        ext: "TXT",
        href: mediaUrls.artifact(apiUrl, job.job_id, "synopsis_txt"),
      });
    }
    if (manifest.tags_csv_path) {
      files.push({
        name: `${manifest.video_id}_tags.csv`,
        desc: "Catalogue genres, moods, and advisory tags",
        ext: "CSV",
        href: mediaUrls.artifact(apiUrl, job.job_id, "tags_csv"),
      });
    }
  }

  // Decide active video stream URL
  let activeSrc = mediaUrls.source(apiUrl, job.job_id);
  let activeTitle = "Original Source Video";
  let aspectClass = "aspect-video";
  if (playerTab === "landscape" && manifest?.highlights?.reel_path) {
    activeSrc = `${mediaUrls.highlights(apiUrl, job.job_id, "landscape")}&v=${mediaVersion}`;
    activeTitle = "Edited Highlight Reel (16:9)";
  } else if (playerTab === "vertical" && manifest?.highlights?.vertical_reel_path) {
    activeSrc = `${mediaUrls.highlights(apiUrl, job.job_id, "vertical")}&v=${mediaVersion}`;
    activeTitle = "Vertical 9:16 Highlight Clip";
    aspectClass = "aspect-[9/16] max-w-[320px] mx-auto";
  } else if (playerTab === "burned" && manifest?.burned_video_path) {
    activeSrc = `${mediaUrls.artifact(apiUrl, job.job_id, "burned")}?v=${mediaVersion}`;
    activeTitle = "Burned Captions MP4";
  } else if (playerTab === "dubbed" && dubLangs.length) {
    activeSrc = `${mediaUrls.dubbed(apiUrl, job.job_id, activeDubLang)}?v=${mediaVersion}`;
    activeTitle = `Dubbed Audio Track (${activeDubLang.toUpperCase()})`;
  } else if (playerTab === "hls" && manifest?.hls_playlist_path) {
    activeSrc = mediaUrls.hls(apiUrl, job.job_id);
    activeTitle = "Adaptive HLS Master Stream";
  }

  return (
    <div data-tool={toolKey}>
      {/* Hero Banner */}
      <div className="rh">
        <div className="rl">
          <div className="rth">
            <RealThumbnail
              src={mediaUrls.thumbnail(apiUrl, job.job_id)}
              alt={job.video_id}
              label={job.video_id}
            />
          </div>
          <div>
            <div className="rk">{toolMeta.n}</div>
            <h1>{job.video_id}</h1>
            <div className="rsub">
              {isRunning
                ? "Processing on backend. You can browse other pages and return anytime."
                : job.status === "cancelled"
                  ? "Cancelled cleanly at your request."
                  : job.status === "failed"
                    ? job.error || "Job failed."
                    : `Finished in ${elapsedSec} sec`}
            </div>
          </div>
        </div>

        <div className="ringw">
          <svg viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="42" className="rt" />
            <circle
              cx="50"
              cy="50"
              r="42"
              className="rp"
              strokeDasharray="263.9"
              strokeDashoffset={263.9 * (1 - pct / 100)}
              transform="rotate(-90 50 50)"
            />
          </svg>
          <div id="pct">{job.status === "done" ? "✓" : `${pct}%`}</div>
        </div>

        <div className="rstats">
          <div>
            <small>Time so far</small>
            <b>{fmtClock(elapsedSec)}</b>
          </div>
          <div>
            <small>Status</small>
            <b style={{ textTransform: "capitalize" }}>{job.status}</b>
          </div>
          <div>
            <small>Stages done</small>
            <b>
              {doneCount} of {orderedStageKeys.length}
            </b>
          </div>
          <div>
            <small>Video length</small>
            <b>{fmtClock(manifest?.media_info?.duration_s || preview?.duration_s || 0)}</b>
          </div>
          {isRunning && (
            <div style={{ marginLeft: "auto" }}>
              <button
                type="button"
                className="btn danger"
                disabled={cancelling}
                onClick={async () => {
                  setCancelling(true);
                  await onCancelJob(job.job_id);
                  setCancelling(false);
                }}
              >
                <StopCircle className="w-4 h-4" />
                {cancelling ? "Cancelling…" : "Cancel task"}
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="rg">
        {/* Left Vertical Timeline */}
        <div className="card tl">
          <h3>What’s happening</h3>
          {orderedStageKeys.map((stKey, idx) => {
            const rec = job.stages[stKey];
            const st = rec?.status || (idx === 0 && isRunning ? "running" : "pending");
            const meta = STAGE_LABELS[stKey] || { title: stKey, desc: "" };
            const cls =
              st === "done" ? "dn" : st === "running" ? "rn" : st === "failed" ? "er" : "pd";
            return (
              <div key={stKey} className={`tstep ${cls}`}>
                <div className="mk2">{st === "done" ? "✓" : st === "failed" ? "!" : idx + 1}</div>
                <div className="tx">
                  <b>{meta.title}</b>
                  <small>
                    {meta.desc}
                    {rec?.elapsed_s ? ` (${rec.elapsed_s.toFixed(1)}s)` : ""}
                  </small>
                  <div className="sbar">
                    <i style={{ width: st === "done" ? "100%" : "60%" }} />
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Right Column: Live View OR Results + Activity Log */}
        <div>
          {isRunning ? (
            <div className="card live">
              <div className="lvh">
                <b>{STAGE_LABELS[currentStageEntry]?.title || "Processing video"}</b>
                <span className="grow" />
                <span className="lv">
                  <i className="dot" />
                  Live
                </span>
              </div>
              <div className="lvb">
                {preview && preview.shots.length > 0 && currentStageEntry === "shots" ? (
                  <div>
                    <div className="big">
                      <b>{preview.shots.length}</b> shots found
                    </div>
                    <div className="sg">
                      {preview.shots.slice(0, 12).map((sh) => (
                        <div key={sh.shot_id} className="sc">
                          <RealThumbnail
                            src={mediaUrls.shotFrame(apiUrl, job.job_id, sh.shot_id)}
                            alt={`Shot ${sh.shot_id}`}
                            label={`Shot ${sh.shot_id + 1}`}
                          />
                          <span>{fmtClock(sh.start_s)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : preview && preview.transcript.length > 0 ? (
                  <div>
                    <div className="wvl">
                      {Array.from({ length: 48 }, (_, i) => (
                        <i
                          key={i}
                          style={{
                            height: `${24 + Math.abs(Math.sin(i * 0.9) * Math.cos(i * 0.3)) * 70}%`,
                          }}
                        />
                      ))}
                    </div>
                    {preview.transcript.slice(0, 5).map((line, i) => (
                      <div key={i} className="ln-row">
                        <span
                          className="av2"
                          style={{ background: i % 2 === 0 ? "#c98a12" : "#14817a" }}
                        >
                          {(line.speaker || "S")[0]}
                        </span>
                        <div>
                          <small>
                            {fmtClock(line.start_s)} · {line.speaker || "Speaker"}
                          </small>
                          {line.text}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="lvp">
                    <div className="scene">
                      <RealThumbnail
                        src={mediaUrls.thumbnail(apiUrl, job.job_id)}
                        alt={job.video_id}
                        label={job.video_id}
                      />
                      <i className="scan" />
                    </div>
                    <div className="spec">
                      <div>
                        <small>Original</small>
                        <b>
                          {preview?.width && preview?.height
                            ? `${preview.width} × ${preview.height}`
                            : "Source video"}
                        </b>
                        <span>
                          {preview?.input_size_bytes
                            ? `${(preview.input_size_bytes / (1024 * 1024)).toFixed(1)} MB`
                            : "Inspecting…"}
                        </span>
                      </div>
                      <span className="ar">→</span>
                      <div>
                        <small>Working copy</small>
                        <b>Analysing streams</b>
                        <span>
                          {preview?.proxy_size_bytes
                            ? `${(preview.proxy_size_bytes / (1024 * 1024)).toFixed(1)} MB`
                            : "Running audio & frame prep"}
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
              <div className="card pad">
                <h3 style={{ fontSize: 24, marginBottom: 16 }}>
                  {job.status === "cancelled"
                    ? "Job cancelled"
                    : job.status === "failed"
                      ? "Job failed"
                      : "Your results are ready"}
                </h3>

                {manifest && (
                  <div className="rs3">
                    <div>
                      <b>{manifest.shots.length || manifest.transcript.length}</b>
                      <span>
                        {manifest.shots.length ? "shots detected" : "transcript lines"}
                      </span>
                    </div>
                    <div>
                      <b>
                        {Math.max(
                          subLangs.length,
                          dubLangs.length,
                          manifest.highlights ? 1 : 0,
                          manifest.summary?.scenes?.length || 0
                        )}
                      </b>
                      <span>
                        {subLangs.length
                          ? "subtitle languages"
                          : dubLangs.length
                            ? "dubbed tracks"
                            : manifest.summary?.scenes?.length
                              ? "chapters built"
                              : "outputs built"}
                      </span>
                    </div>
                    <div>
                      <b>{pendingReviewCount}</b>
                      <span>items waiting review</span>
                    </div>
                  </div>
                )}

                {pendingReviewCount > 0 && (
                  <div
                    className="note"
                    style={{
                      display: "flex",
                      gap: 14,
                      alignItems: "center",
                      flexWrap: "wrap",
                    }}
                  >
                    <div style={{ flex: 1, minWidth: 220 }}>
                      <b>
                        {pendingReviewCount} item{pendingReviewCount > 1 ? "s" : ""} need a person.
                      </b>{" "}
                      Open the Review queue to check and approve before publishing.
                    </div>
                    <button
                      type="button"
                      className="btn c"
                      onClick={() => onNavigate("review")}
                    >
                      Open Review queue
                    </button>
                  </div>
                )}

                {manifest && (
                  <>
                    {/* Video Player Switcher */}
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: 8,
                        marginTop: 18,
                        marginBottom: 12,
                      }}
                    >
                      <button
                        type="button"
                        className={`btn sm ${playerTab === "original" ? "c" : ""}`}
                        onClick={() => setPlayerTab("original")}
                      >
                        <Film className="w-3.5 h-3.5" /> Original
                      </button>
                      {manifest.highlights?.reel_path && (
                        <button
                          type="button"
                          className={`btn sm ${playerTab === "landscape" ? "c" : ""}`}
                          onClick={() => setPlayerTab("landscape")}
                        >
                          <Sparkles className="w-3.5 h-3.5" /> 16:9 Highlight Reel
                        </button>
                      )}
                      {manifest.highlights?.vertical_reel_path && (
                        <button
                          type="button"
                          className={`btn sm ${playerTab === "vertical" ? "c" : ""}`}
                          onClick={() => setPlayerTab("vertical")}
                        >
                          <Smartphone className="w-3.5 h-3.5" /> 9:16 Vertical
                        </button>
                      )}
                      {manifest.burned_video_path && (
                        <button
                          type="button"
                          className={`btn sm ${playerTab === "burned" ? "c" : ""}`}
                          onClick={() => setPlayerTab("burned")}
                        >
                          Burned Captions
                        </button>
                      )}
                      {dubLangs.map((lang) => (
                        <button
                          type="button"
                          key={lang}
                          className={`btn sm ${
                            playerTab === "dubbed" && activeDubLang === lang ? "c" : ""
                          }`}
                          onClick={() => {
                            setActiveDubLang(lang);
                            setPlayerTab("dubbed");
                          }}
                        >
                          Dubbed ({lang.toUpperCase()})
                        </button>
                      ))}
                      {manifest.hls_playlist_path && (
                        <button
                          type="button"
                          className={`btn sm ${playerTab === "hls" ? "c" : ""}`}
                          onClick={() => setPlayerTab("hls")}
                        >
                          HLS Stream
                        </button>
                      )}

                      {tracks.length > 0 && (
                        <div style={{ marginLeft: "auto", display: "flex", gap: 6, alignItems: "center" }}>
                          <Subtitles className="w-4 h-4 mu" />
                          <select
                            value={captionLang}
                            onChange={(e) => setCaptionLang(e.target.value)}
                            style={{
                              border: "1px solid var(--ln)",
                              borderRadius: 8,
                              padding: "4px 8px",
                              background: "var(--sf)",
                            }}
                          >
                            <option value="off">Captions Off</option>
                            {tracks.map((tr) => (
                              <option key={tr.lang} value={tr.lang}>
                                {tr.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      )}
                    </div>

                    <VideoPlayer
                      src={activeSrc}
                      title={activeTitle}
                      isHls={playerTab === "hls"}
                      tracks={tracks}
                      activeCaptionLang={captionLang}
                      seekTo={seekTo}
                      aspectClass={aspectClass}
                    />
                  </>
                )}

                {files.length > 0 && (
                  <>
                    <h4 style={{ margin: "20px 0 6px" }}>Files</h4>
                    {files.map((f) => (
                      <div key={f.name} className="fr">
                        <span className="ico">{f.ext}</span>
                        <div className="g">
                          <b>{f.name}</b>
                          <small>{f.desc}</small>
                        </div>
                        <a href={f.href} download={f.name} className="btn sm">
                          <Download className="w-3.5 h-3.5" />
                          Download
                        </a>
                      </div>
                    ))}
                  </>
                )}

                {/* Employee Shot & Trim Clip Editor when shots exist */}
                {manifest && manifest.shots.length > 0 && (
                  <div style={{ marginTop: 22, paddingTop: 18, borderTop: "1px solid var(--ln)" }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 12,
                        marginBottom: 12,
                        flexWrap: "wrap",
                      }}
                    >
                      <h4 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
                        <Scissors className="w-4 h-4" /> Edit & rebuild clip
                      </h4>
                      <div className="pl">
                        <button
                          type="button"
                          aria-pressed={editorMode === "shots"}
                          onClick={() => setEditorMode("shots")}
                        >
                          Select shots ({selectedShots.length})
                        </button>
                        <button
                          type="button"
                          aria-pressed={editorMode === "trim"}
                          onClick={() => setEditorMode("trim")}
                        >
                          Custom time range
                        </button>
                      </div>
                    </div>

                    {editorMode === "shots" ? (
                      <div className="sg" style={{ marginBottom: 14 }}>
                        {manifest.shots.map((sh) => {
                          const picked = selectedShots.includes(sh.shot_id);
                          return (
                            <button
                              type="button"
                              key={sh.shot_id}
                              onClick={() =>
                                setSelectedShots((prev) =>
                                  prev.includes(sh.shot_id)
                                    ? prev.filter((id) => id !== sh.shot_id)
                                    : [...prev, sh.shot_id].sort((a, b) => a - b)
                                )
                              }
                              className="sc"
                              style={{
                                border: picked ? "3px solid var(--c)" : "1px solid var(--ln)",
                                padding: 0,
                              }}
                            >
                              <RealThumbnail
                                src={mediaUrls.shotFrame(apiUrl, job.job_id, sh.shot_id)}
                                alt={`Shot ${sh.shot_id}`}
                                label={`Shot ${sh.shot_id + 1}`}
                              />
                              <span>
                                {picked ? "✓ " : ""}
                                {fmtClock(sh.start_s)}–{fmtClock(sh.end_s)}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    ) : (
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "1fr 1fr",
                          gap: 12,
                          marginBottom: 14,
                        }}
                      >
                        <label>
                          <small className="mu">Start time (sec)</small>
                          <input
                            type="number"
                            step="0.2"
                            min={0}
                            value={trimStart}
                            onChange={(e) => setTrimStart(Number(e.target.value))}
                            className="desk-input"
                            style={{ padding: "8px 12px" }}
                          />
                        </label>
                        <label>
                          <small className="mu">End time (sec)</small>
                          <input
                            type="number"
                            step="0.2"
                            min={0.2}
                            value={trimEnd}
                            onChange={(e) => setTrimEnd(Number(e.target.value))}
                            className="desk-input"
                            style={{ padding: "8px 12px" }}
                          />
                        </label>
                      </div>
                    )}

                    <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
                      <label style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                        <input
                          type="checkbox"
                          checked={makeVertical}
                          onChange={(e) => setMakeVertical(e.target.checked)}
                        />
                        Include 9:16 vertical clip
                      </label>
                      <button
                        type="button"
                        className="btn c"
                        disabled={
                          rebuilding || (editorMode === "shots" && selectedShots.length === 0)
                        }
                        onClick={() => void handleRebuild(editorMode)}
                      >
                        {rebuilding ? "Building clip…" : "Rebuild edited clip"}
                      </button>
                    </div>
                  </div>
                )}

                {manifest?.transcript && manifest.transcript.length > 0 && (
                  <div style={{ marginTop: 22, paddingTop: 16, borderTop: "1px solid var(--ln)" }}>
                    <h4 style={{ marginBottom: 8 }}>Transcript timeline (click to jump)</h4>
                    <div style={{ maxHeight: 210, overflowY: "auto" }}>
                      {manifest.transcript.map((seg, i) => (
                        <button
                          type="button"
                          key={i}
                          onClick={() => {
                            setPlayerTab("original");
                            setSeekTo({ time: seg.start_s, seq: Date.now() });
                          }}
                          style={{
                            width: "100%",
                            textAlign: "left",
                            border: 0,
                            borderBottom: "1px solid var(--ln)",
                            background: "transparent",
                            padding: "8px 4px",
                            display: "flex",
                            gap: 12,
                          }}
                        >
                          <span className="tc2">{fmtClock(seg.start_s)}</span>
                          <span style={{ flex: 1 }}>{seg.text}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div style={{ display: "flex", gap: 10, marginTop: 20, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn dark"
                    onClick={() => onNavigate("home")}
                  >
                    Back to Home
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => onNavigate(`tool:${toolKey}`)}
                  >
                    Run another {toolMeta.n.toLowerCase()}
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Activity Log */}
          <div className="card logc">
            <h3>Activity</h3>
            <div>
              {preview?.logs?.length ? (
                preview.logs.slice(0, 14).map((l, idx) => (
                  <div key={idx} className={`lg ${l.highlight ? "h" : ""}`}>
                    <time>{fmtClock(l.t_s)}</time>
                    <span>{l.msg}</span>
                  </div>
                ))
              ) : (
                orderedStageKeys.map((k) => {
                  const rec = job.stages[k];
                  return (
                    <div key={k} className="lg h">
                      <time>{rec?.elapsed_s ? `${rec.elapsed_s.toFixed(0)}s` : "—"}</time>
                      <span>
                        {STAGE_LABELS[k]?.title || k}: {rec?.status || "queued"}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
