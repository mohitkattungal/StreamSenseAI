"use client";

import {
  Activity,
  BarChart3,
  CheckCircle2,
  CopyCheck,
  Film,
  Loader2,
  Play,
  Search,
  Settings,
  StopCircle,
  UploadCloud,
  Wifi,
  WifiOff,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { StudioEditor } from "@/components/StudioEditor";
import {
  cancelJob,
  checkDuplicateFile,
  DEFAULT_API_BASE,
  DuplicateMatch,
  fetchHealth,
  fetchMetrics,
  getJob,
  getManifest,
  HealthResponse,
  ingestVideo,
  JobStatusResponse,
  listJobs,
  PipelineManifest,
  PipelineOptions,
  searchClips,
  SearchHit,
} from "@/lib/api";

type ActiveTab = "workspace" | "search" | "metrics";

const DEFAULT_OPTIONS: PipelineOptions = {
  run_vision: true,
  run_audio_separation: false,
  run_speech: true,
  run_dubbing: false,
  run_vlm: true,
  run_search_index: true,
  run_highlights: true,
  run_transcode: false,
};

export default function StudioHomePage() {
  const [apiUrl, setApiUrl] = useState<string>(DEFAULT_API_BASE);
  const [apiKey, setApiKey] = useState<string>("");
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [tab, setTab] = useState<ActiveTab>("workspace");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);

  const [jobs, setJobs] = useState<JobStatusResponse[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [manifest, setManifest] = useState<PipelineManifest | null>(null);

  // Upload state
  const [file, setFile] = useState<File | null>(null);
  const [options, setOptions] = useState<PipelineOptions>(DEFAULT_OPTIONS);
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);

  // Search & Dedup state
  const [query, setQuery] = useState<string>("goal celebration crowd");
  const [searchResults, setSearchResults] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState<boolean>(false);
  const [searchErr, setSearchErr] = useState<string | null>(null);

  const [dupFile, setDupFile] = useState<File | null>(null);
  const [dupResults, setDupResults] = useState<DuplicateMatch[] | null>(null);
  const [checkingDup, setCheckingDup] = useState<boolean>(false);

  // Metrics state
  const [metricsData, setMetricsData] = useState<Record<string, unknown> | null>(null);

  const refreshConnectionAndJobs = useCallback(async () => {
    try {
      const [h, jList] = await Promise.all([fetchHealth(apiUrl), listJobs(apiUrl)]);
      setHealth(h);
      setHealthErr(null);
      setJobs(jList);
      if (!activeJobId && jList.length > 0) {
        setActiveJobId(jList[0].job_id);
      }
    } catch (err) {
      setHealth(null);
      setHealthErr(err instanceof Error ? err.message : "Backend unreachable");
    }
  }, [apiUrl, activeJobId]);

  const loadActiveManifest = useCallback(
    async (jid: string) => {
      try {
        const m = await getManifest(apiUrl, jid);
        setManifest(m);
      } catch {
        setManifest(null);
      }
    },
    [apiUrl]
  );

  useEffect(() => {
    void refreshConnectionAndJobs();
  }, [refreshConnectionAndJobs]);

  const activeJob = jobs.find((j) => j.job_id === activeJobId) || null;

  // Poll running/queued job automatically every 2s
  useEffect(() => {
    if (!activeJobId) {
      setManifest(null);
      return;
    }
    const current = jobs.find((j) => j.job_id === activeJobId);
    if (current?.manifest_path) {
      void loadActiveManifest(activeJobId);
    } else {
      setManifest(null);
    }

    const anyActive = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!anyActive) return;

    const timer = setInterval(async () => {
      try {
        const [updatedJob, jList] = await Promise.all([
          getJob(apiUrl, activeJobId),
          listJobs(apiUrl),
        ]);
        setJobs(jList);
        if (updatedJob.manifest_path) {
          await loadActiveManifest(activeJobId);
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 2000);

    return () => clearInterval(timer);
  }, [activeJobId, jobs.map((j) => `${j.job_id}:${j.status}`).join(","), apiUrl, loadActiveManifest]);

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setUploadErr(null);
    try {
      const created = await ingestVideo(apiUrl, file, options, apiKey);
      setActiveJobId(created.job_id);
      setFile(null);
      await refreshConnectionAndJobs();
    } catch (err) {
      setUploadErr(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function handleCancel(jobId: string) {
    try {
      await cancelJob(apiUrl, jobId, apiKey);
      await refreshConnectionAndJobs();
      await loadActiveManifest(jobId);
    } catch (err) {
      setUploadErr(err instanceof Error ? err.message : "Cancel failed");
    }
  }

  async function handleSearch() {
    if (!query.trim()) return;
    setSearching(true);
    setSearchErr(null);
    try {
      const hits = await searchClips(apiUrl, query.trim(), 8, apiKey);
      setSearchResults(hits);
    } catch (err) {
      setSearchErr(err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  }

  async function handleDupCheck() {
    if (!dupFile) return;
    setCheckingDup(true);
    try {
      const res = await checkDuplicateFile(apiUrl, dupFile, apiKey);
      setDupResults(res);
    } finally {
      setCheckingDup(false);
    }
  }

  async function handleLoadMetrics() {
    const data = await fetchMetrics(apiUrl);
    setMetricsData(data);
  }

  useEffect(() => {
    if (tab === "metrics" && !metricsData) {
      void handleLoadMetrics();
    }
  }, [tab]);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Studio Header */}
      <header className="sticky top-0 z-30 border-b border-[#232a3b] bg-[#0c0f17]/95 backdrop-blur">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Film className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold text-white tracking-tight">StreamSense Studio</h1>
              <p className="text-[11px] text-slate-400">
                OTT Employee Video Intelligence & Clip Editor
              </p>
            </div>
          </div>

          {/* Center Navigation */}
          <nav className="hidden md:flex items-center gap-1 rounded-xl bg-[#131826] border border-[#232a3b] p-1">
            <button
              onClick={() => setTab("workspace")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "workspace"
                  ? "bg-blue-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Play className="w-3.5 h-3.5" />
              Video Studio
            </button>
            <button
              onClick={() => setTab("search")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "search"
                  ? "bg-blue-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Search className="w-3.5 h-3.5" />
              Search & Dedup
            </button>
            <button
              onClick={() => setTab("metrics")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "metrics"
                  ? "bg-blue-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" />
              Benchmarks
            </button>
          </nav>

          {/* Right Status & Settings */}
          <div className="flex items-center gap-2.5">
            {health ? (
              <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-300">
                <Wifi className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">
                  Online • {health.device.toUpperCase()} • {health.search_backend.toUpperCase()}
                </span>
                <span className="sm:hidden">Online</span>
              </div>
            ) : (
              <div
                title={healthErr || "FastAPI disconnected"}
                className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-xs text-rose-300"
              >
                <WifiOff className="w-3.5 h-3.5" />
                API Offline
              </div>
            )}

            <button
              onClick={() => setShowSettings((s) => !s)}
              className="rounded-lg border border-[#232a3b] bg-[#131826] hover:bg-slate-800 p-2 text-slate-300 transition"
              title="Backend Connection Settings"
            >
              <Settings className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Collapsible Backend Connection Bar */}
        {showSettings && (
          <div className="border-t border-[#232a3b] bg-[#111520] px-6 py-3">
            <div className="max-w-[1440px] mx-auto flex flex-wrap items-end gap-4">
              <div className="flex-1 min-w-[220px]">
                <label className="block text-[11px] font-medium text-slate-400 mb-1">
                  FastAPI Backend URL
                </label>
                <input
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  className="w-full rounded-lg border border-[#283146] bg-[#090b10] px-3 py-1.5 text-xs text-white"
                />
              </div>
              <div className="flex-1 min-w-[200px]">
                <label className="block text-[11px] font-medium text-slate-400 mb-1">
                  X-API-Key (optional)
                </label>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="Leave blank if not set in .env"
                  className="w-full rounded-lg border border-[#283146] bg-[#090b10] px-3 py-1.5 text-xs text-white"
                />
              </div>
              <button
                onClick={() => void refreshConnectionAndJobs()}
                className="rounded-lg bg-blue-600 hover:bg-blue-500 px-3.5 py-1.5 text-xs font-semibold text-white"
              >
                Reconnect
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {tab === "workspace" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left Sidebar: Upload + Recent Jobs */}
            <aside className="lg:col-span-4 xl:col-span-3 space-y-5">
              {/* Upload Card */}
              <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 space-y-3.5">
                <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                  <UploadCloud className="w-4 h-4 text-blue-400" />
                  1. Upload Video
                </h2>

                <label className="block rounded-xl border-2 border-dashed border-[#2b354b] hover:border-blue-500/60 bg-[#0c1018] p-4 text-center cursor-pointer transition">
                  <input
                    type="file"
                    accept=".mp4,.mkv,.mov,.avi"
                    onChange={(e) => setFile(e.target.files?.[0] || null)}
                    className="hidden"
                  />
                  <UploadCloud className="w-6 h-6 text-slate-400 mx-auto mb-1.5" />
                  {file ? (
                    <div className="text-xs font-medium text-blue-300 truncate">{file.name}</div>
                  ) : (
                    <div className="text-xs text-slate-400">
                      Click to choose <span className="text-slate-200 font-medium">.mp4 / .mov</span>
                    </div>
                  )}
                </label>

                <div className="space-y-2 text-xs text-slate-300">
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>People & Object Tracking</span>
                    <input
                      type="checkbox"
                      checked={options.run_vision}
                      onChange={(e) => setOptions({ ...options, run_vision: e.target.checked })}
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>Subtitles (EN / HI / MR)</span>
                    <input
                      type="checkbox"
                      checked={options.run_speech}
                      onChange={(e) => setOptions({ ...options, run_speech: e.target.checked })}
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>AI Summary & Tags</span>
                    <input
                      type="checkbox"
                      checked={options.run_vlm}
                      onChange={(e) => setOptions({ ...options, run_vlm: e.target.checked })}
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>Highlights & 9:16 Reel</span>
                    <input
                      type="checkbox"
                      checked={options.run_highlights}
                      onChange={(e) =>
                        setOptions({ ...options, run_highlights: e.target.checked })
                      }
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>Index for Clip Search</span>
                    <input
                      type="checkbox"
                      checked={options.run_search_index}
                      onChange={(e) =>
                        setOptions({ ...options, run_search_index: e.target.checked })
                      }
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer text-slate-400">
                    <span>Hindi Voice Dubbing (Slower)</span>
                    <input
                      type="checkbox"
                      checked={options.run_dubbing}
                      onChange={(e) => setOptions({ ...options, run_dubbing: e.target.checked })}
                      className="rounded border-slate-600 bg-slate-800 text-blue-500"
                    />
                  </label>
                </div>

                <button
                  onClick={handleUpload}
                  disabled={!file || uploading || !health}
                  className="w-full rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 py-2.5 text-xs font-semibold text-white flex items-center justify-center gap-2 transition"
                >
                  {uploading ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                  {uploading ? "Uploading..." : "Start Processing"}
                </button>

                {uploadErr && (
                  <div className="rounded-lg bg-rose-500/15 border border-rose-500/30 p-2.5 text-xs text-rose-200">
                    {uploadErr}
                  </div>
                )}
              </div>

              {/* Recent Jobs Queue */}
              <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Activity className="w-4 h-4 text-emerald-400" />
                    2. Recent Jobs ({jobs.length})
                  </h2>
                  <button
                    onClick={() => void refreshConnectionAndJobs()}
                    className="text-[11px] text-blue-400 hover:text-blue-300"
                  >
                    Refresh
                  </button>
                </div>

                {jobs.length === 0 ? (
                  <p className="text-xs text-slate-500 py-4 text-center">
                    No videos processed yet. Upload a clip above to begin.
                  </p>
                ) : (
                  <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
                    {jobs.map((j) => {
                      const selected = j.job_id === activeJobId;
                      const isAct = j.status === "queued" || j.status === "running";
                      return (
                        <div
                          key={j.job_id}
                          onClick={() => setActiveJobId(j.job_id)}
                          className={`rounded-lg border p-2.5 cursor-pointer transition ${
                            selected
                              ? "border-blue-500 bg-blue-500/10"
                              : "border-[#232a3b] bg-[#0e121b] hover:border-slate-700"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-200 truncate">
                              {j.video_id}
                            </span>
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                                j.status === "done"
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : j.status === "cancelled"
                                    ? "bg-amber-500/20 text-amber-300"
                                    : j.status === "failed"
                                      ? "bg-rose-500/20 text-rose-300"
                                      : "bg-blue-500/20 text-blue-300"
                              }`}
                            >
                              {j.status}
                            </span>
                          </div>
                          <div className="flex items-center justify-between mt-1.5">
                            <span className="text-[10px] text-slate-500 font-mono">{j.job_id}</span>
                            {isAct && (
                              <button
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void handleCancel(j.job_id);
                                }}
                                className="inline-flex items-center gap-1 rounded bg-rose-600/90 hover:bg-rose-500 px-2 py-0.5 text-[10px] font-semibold text-white"
                              >
                                <StopCircle className="w-3 h-3" />
                                Cancel
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </aside>

            {/* Right Main Studio */}
            <section className="lg:col-span-8 xl:col-span-9">
              {activeJob ? (
                <StudioEditor
                  apiUrl={apiUrl}
                  apiKey={apiKey}
                  job={activeJob}
                  manifest={manifest}
                  onCancelJob={handleCancel}
                  onManifestUpdated={async () => {
                    if (activeJobId) await loadActiveManifest(activeJobId);
                  }}
                />
              ) : (
                <div className="rounded-2xl border border-[#232a3b] bg-[#111520] p-10 text-center space-y-4">
                  <div className="mx-auto w-14 h-14 rounded-2xl bg-blue-500/15 border border-blue-500/30 flex items-center justify-center">
                    <Film className="w-7 h-7 text-blue-400" />
                  </div>
                  <h2 className="text-lg font-semibold text-white">
                    Welcome to StreamSense OTT Studio
                  </h2>
                  <p className="text-sm text-slate-400 max-w-lg mx-auto">
                    Upload a short video on the left to automatically detect scenes, track
                    subjects, generate English/Hindi/Marathi subtitles, cut a 16:9 highlight reel,
                    and build a 9:16 mobile reel — then customize shots right here.
                  </p>
                </div>
              )}
            </section>
          </div>
        )}

        {/* Search & Duplicate Tab */}
        {tab === "search" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-5 space-y-4">
              <h2 className="text-base font-semibold text-white flex items-center gap-2">
                <Search className="w-4 h-4 text-blue-400" />
                Multimodal Clip Search
              </h2>
              <div className="flex gap-2">
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Describe a moment (e.g. players running, goal celebration)"
                  className="flex-1 rounded-lg border border-[#283146] bg-[#090b10] px-3.5 py-2 text-sm text-white"
                />
                <button
                  onClick={handleSearch}
                  disabled={searching}
                  className="rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2 text-xs font-semibold text-white"
                >
                  {searching ? "Searching..." : "Search"}
                </button>
              </div>
              {searchErr && <p className="text-xs text-rose-300">{searchErr}</p>}
              <div className="space-y-2 max-h-96 overflow-y-auto">
                {searchResults.map((hit) => (
                  <div
                    key={hit.point_id}
                    className="rounded-lg border border-[#232a3b] bg-[#0e121b] p-3 flex items-center justify-between gap-3"
                  >
                    <div>
                      <div className="text-xs font-semibold text-white">
                        {hit.video_id} • Shot #{hit.shot_id} ({hit.start_s.toFixed(1)}s–
                        {hit.end_s.toFixed(1)}s)
                      </div>
                      <div className="text-xs text-slate-400 mt-0.5">
                        {String(hit.metadata?.description || "Indexed multimodal clip")}
                      </div>
                    </div>
                    <span className="rounded bg-emerald-500/15 text-emerald-300 px-2 py-1 text-xs font-mono">
                      {hit.score.toFixed(3)}
                    </span>
                  </div>
                ))}
                {searchResults.length === 0 && !searching && (
                  <p className="text-xs text-slate-500 text-center py-8">
                    Process at least one video with &ldquo;Index for Clip Search&rdquo; enabled,
                    then search here.
                  </p>
                )}
              </div>
            </div>

            <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-5 space-y-4">
              <h2 className="text-base font-semibold text-white flex items-center gap-2">
                <CopyCheck className="w-4 h-4 text-amber-400" />
                Duplicate / Re-Upload Detector
              </h2>
              <input
                type="file"
                accept=".wav,.mp4,.mp3"
                onChange={(e) => setDupFile(e.target.files?.[0] || null)}
                className="block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-2 file:text-xs file:font-semibold file:text-white hover:file:bg-slate-700"
              />
              <button
                onClick={handleDupCheck}
                disabled={!dupFile || checkingDup}
                className="rounded-lg bg-amber-600 hover:bg-amber-500 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white"
              >
                {checkingDup ? "Checking Fingerprint..." : "Check for Duplicate"}
              </button>

              {dupResults && (
                <div className="space-y-2">
                  {dupResults.length === 0 ? (
                    <div className="rounded-lg bg-emerald-500/10 border border-emerald-500/30 p-3 text-xs text-emerald-300 flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4" />
                      No matching re-uploads found in fingerprint index.
                    </div>
                  ) : (
                    dupResults.map((d) => (
                      <div
                        key={d.candidate_video_id}
                        className="rounded-lg border border-[#232a3b] bg-[#0e121b] p-3 text-xs flex justify-between"
                      >
                        <span className="font-semibold text-white">{d.candidate_video_id}</span>
                        <span className={d.is_duplicate ? "text-rose-300" : "text-slate-300"}>
                          Score {d.combined_score.toFixed(2)} •{" "}
                          {d.is_duplicate ? "DUPLICATE MATCH" : "Partial overlap"}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Benchmarks Tab */}
        {tab === "metrics" && (
          <div className="rounded-xl border border-[#232a3b] bg-[#111520] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-white">
                Evaluation Metrics (Live from <code>reports/metrics.json</code>)
              </h2>
              <button
                onClick={() => void handleLoadMetrics()}
                className="rounded-lg bg-blue-600 hover:bg-blue-500 px-3 py-1.5 text-xs font-semibold text-white"
              >
                Reload
              </button>
            </div>
            {metricsData ? (
              <pre className="rounded-xl bg-[#090b10] border border-[#232a3b] p-4 text-xs text-slate-300 overflow-auto max-h-[600px]">
                {JSON.stringify(metricsData, null, 2)}
              </pre>
            ) : (
              <p className="text-xs text-slate-400">Loading evaluation metrics...</p>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
