"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  DEFAULT_API_BASE,
  type HealthResponse,
  type JobPreviewResponse,
  type JobStatusResponse,
  type LibraryItem,
  type PipelineManifest,
  type ReviewItem,
  type RoleId,
  type ToolId,
  type WizToolId,
  cancelJob,
  fetchHealth,
  fetchLibrary,
  getJob,
  getJobPreview,
  getManifest,
  getReviewQueue,
  ingestVideo,
  listJobs,
  runFromLibrary,
} from "@/lib/api";
import { ROLES, TOOLS, TOOL_ORDER, WIZARD_OPTS, wizardStateToOptions } from "@/lib/desk";
import { ActiveJobView } from "@/components/ActiveJobView";
import { CheckDuplicateView } from "@/components/CheckDuplicateView";
import { BrandMark, NavIcon, ToolGlyph } from "@/components/DeskMedia";
import { GuideView } from "@/components/GuideView";
import { LibraryView } from "@/components/LibraryView";
import { ReviewQueueView } from "@/components/ReviewQueueView";
import { SearchView } from "@/components/SearchView";
import { type WizardState, WizardView } from "@/components/WizardView";

const STAGE_PROGRESS_TOTAL = 5;

function initWizard(tool: WizToolId, selectedJobId: string | null = null): WizardState {
  const defaults = Object.fromEntries(
    WIZARD_OPTS[tool].map((o) => [o.k, Array.isArray(o.v) ? [...o.v] : o.v])
  );
  return {
    tool,
    step: 0,
    sourceMode: selectedJobId ? "library" : "upload",
    selectedJobId,
    uploadFile: null,
    options: defaults,
    submitting: false,
  };
}

export default function StreamSenseDeskPage() {
  const [apiUrl] = useState(DEFAULT_API_BASE);
  const [apiKey] = useState("");
  const [page, setPage] = useState<string>("home");
  const [role, setRole] = useState<RoleId>("sub");
  const [highlightTool, setHighlightTool] = useState<ToolId | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [library, setLibrary] = useState<LibraryItem[]>([]);
  const [jobs, setJobs] = useState<JobStatusResponse[]>([]);
  const [reviewItems, setReviewItems] = useState<ReviewItem[]>([]);
  const [selectedReviewId, setSelectedReviewId] = useState<string | null>(null);

  const [wizard, setWizard] = useState<WizardState>(() => initWizard("sub"));
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatusResponse | null>(null);
  const [activePreview, setActivePreview] = useState<JobPreviewResponse | null>(null);
  const [activeManifest, setActiveManifest] = useState<PipelineManifest | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = setTimeout(() => setToastMsg(null), 2600);
    return () => clearTimeout(t);
  }, [toastMsg]);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [h, lib, js, rev] = await Promise.all([
        fetchHealth(apiUrl),
        fetchLibrary(apiUrl),
        listJobs(apiUrl),
        getReviewQueue(apiUrl),
      ]);
      setHealth(h);
      setLibrary(lib);
      setJobs(js);
      setReviewItems(rev);
      setSelectedReviewId((curr) =>
        curr && rev.some((r) => r.item_id === curr) ? curr : rev[0]?.item_id || null
      );
      if (!activeJobId && js.length > 0) {
        setActiveJobId(js[0].job_id);
      }
    } catch {
      setHealth(null);
    }
  }, [apiUrl, activeJobId]);

  useEffect(() => {
    void refreshWorkspace();
  }, [refreshWorkspace]);

  const refreshActiveJob = useCallback(async () => {
    if (!activeJobId) return;
    try {
      const j = await getJob(apiUrl, activeJobId);
      setActiveJob(j);
      const pv = await getJobPreview(apiUrl, activeJobId);
      setActivePreview(pv);
      if (j.manifest_path && j.status !== "queued" && j.status !== "running") {
        const mf = await getManifest(apiUrl, activeJobId);
        setActiveManifest(mf);
      } else {
        setActiveManifest(null);
      }
    } catch {
      // Ignore transient poll error
    }
  }, [apiUrl, activeJobId]);

  useEffect(() => {
    void refreshActiveJob();
  }, [refreshActiveJob]);

  useEffect(() => {
    const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";
    const anyRunning = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!isRunning && !anyRunning) return;
    const id = setInterval(() => {
      void refreshActiveJob();
      void refreshWorkspace();
    }, 1500);
    return () => clearInterval(id);
  }, [activeJob?.status, jobs, refreshActiveJob, refreshWorkspace]);

  const navigate = (target: string) => {
    setPage(target);
    if (target.startsWith("tool:")) {
      const k = target.split(":")[1] as ToolId;
      if (TOOLS[k]?.kind === "wiz" && wizard.tool !== k) {
        setWizard(initWizard(k as WizToolId));
      }
    }
  };

  const handleStartWizardJob = async () => {
    setWizard((prev) => ({ ...prev, submitting: true }));
    try {
      const opts = wizardStateToOptions(wizard.tool, wizard.options);
      let created: { job_id: string };
      if (wizard.sourceMode === "upload" && wizard.uploadFile) {
        created = await ingestVideo(apiUrl, wizard.uploadFile, opts, apiKey);
      } else if (wizard.selectedJobId) {
        created = await runFromLibrary(apiUrl, wizard.selectedJobId, opts, apiKey);
      } else {
        showToast("Choose a video or upload a file first.");
        return;
      }
      setActiveJobId(created.job_id);
      setActiveManifest(null);
      setActivePreview(null);
      setPage("run");
      await refreshWorkspace();
      await refreshActiveJob();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to start job");
    } finally {
      setWizard((prev) => ({ ...prev, submitting: false }));
    }
  };

  const handleQuickLibraryUpload = async (file: File) => {
    try {
      const created = await ingestVideo(
        apiUrl,
        file,
        {
          tool: "full",
          run_shots: true,
          run_vision: false,
          run_audio_ai: true,
          run_audio_separation: false,
          run_speech: true,
          run_dubbing: false,
          subtitle_langs: ["en", "hi"],
          run_vlm: true,
          run_search_index: true,
          run_highlights: true,
          run_transcode: false,
          quality_preset: "fast",
          require_review: true,
        },
        apiKey
      );
      setActiveJobId(created.job_id);
      setPage("run");
      await refreshWorkspace();
      showToast(`Uploaded ${file.name} and started fast analysis.`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Upload failed");
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      await cancelJob(apiUrl, jobId, apiKey);
      await refreshActiveJob();
      await refreshWorkspace();
      showToast("Task cancelled.");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Cancel failed");
    }
  };

  const roleMeta = ROLES[role];
  const orderedTools = useMemo(
    () => [...roleMeta.t, ...TOOL_ORDER.filter((x) => !roleMeta.t.includes(x))],
    [roleMeta]
  );

  const attentionItems = useMemo(() => {
    const mine = reviewItems.filter((x) => x.team === role);
    const other = reviewItems.filter((x) => x.team !== role);
    return [...mine, ...other].slice(0, 4);
  }, [reviewItems, role]);

  const videoJobLookup = useMemo(() => {
    const map: Record<string, string> = {};
    for (const item of library) {
      if (!map[item.video_id]) {
        map[item.video_id] = item.job_id;
      }
    }
    return map;
  }, [library]);

  const crumbName = (() => {
    if (page === "home") return "Home";
    if (page === "review") return "Review queue";
    if (page === "lib") return "Video library";
    if (page === "guide") return "Guide";
    if (page === "run") {
      return activeJob && activeJob.status !== "queued" && activeJob.status !== "running"
        ? "Job finished"
        : "Job in progress";
    }
    if (page.startsWith("tool:")) {
      const k = page.split(":")[1] as ToolId;
      return TOOLS[k]?.n || "";
    }
    return "";
  })();

  const activePct = (() => {
    if (!activeJob) return "0%";
    if (activeJob.status === "done" || activeJob.status === "partial") return "Done";
    const entries = Object.values(activeJob.stages || {}).filter((s) => s.status !== "skipped");
    if (!entries.length) return "Running";
    const done = entries.filter((s) => s.status === "done").length;
    return `${Math.round((done / entries.length) * 100)}%`;
  })();

  return (
    <div className="desk-shell">
      {/* Left Ink Rail */}
      <aside id="rail">
        <div className="brand">
          <BrandMark />
          StreamSense
        </div>

        <div className="grp">Start here</div>
        <button
          type="button"
          className="nv"
          aria-current={page === "home" ? "page" : undefined}
          onClick={() => navigate("home")}
        >
          <NavIcon name="home" />
          Home
        </button>

        <div className="grp">Your work</div>
        <button
          type="button"
          className="nv"
          aria-current={page === "review" ? "page" : undefined}
          onClick={() => navigate("review")}
        >
          <NavIcon name="rev" />
          Review queue
          {reviewItems.length > 0 && <span className="cnt">{reviewItems.length}</span>}
        </button>

        <button
          type="button"
          className="nv"
          aria-current={page === "lib" ? "page" : undefined}
          onClick={() => navigate("lib")}
        >
          <NavIcon name="lib" />
          Video library
        </button>

        {activeJob && (
          <button
            type="button"
            className="nv"
            data-tool={activeManifest?.tool_used || "sub"}
            aria-current={page === "run" ? "page" : undefined}
            onClick={() => navigate("run")}
          >
            <i />
            Active job
            <span className="cnt" style={{ background: "var(--c)" }}>
              {activePct}
            </span>
          </button>
        )}

        <div className="grp">Tools</div>
        {TOOL_ORDER.map((k) => (
          <button
            type="button"
            key={k}
            className="nv"
            data-tool={k}
            aria-current={page === `tool:${k}` ? "page" : undefined}
            onClick={() => navigate(`tool:${k}`)}
          >
            <i />
            {TOOLS[k].navLabel}
          </button>
        ))}

        <div className="help">
          <b>Not sure what to use?</b>
          Open the guide. It matches what you have to the right tool.
          <br />
          <button
            type="button"
            className="btn sm"
            style={{ marginTop: 10, background: "#fff", color: "var(--ink)" }}
            onClick={() => navigate("guide")}
          >
            Open guide
          </button>
        </div>
      </aside>

      {/* Main Content Wrap */}
      <div id="wrap">
        <header id="hd">
          <div className="crumb">
            StreamSense / <b>{crumbName}</b>
          </div>
          <div className="grow" />
          <div className={`status-pill ${health ? "" : "off"}`}>
            <span className="sdot" />
            {health ? `Connected · ${health.device.toUpperCase()}` : "Backend offline"}
          </div>
          <label className="role">
            <span>Working as</span>
            <select
              value={role}
              onChange={(e) => {
                setRole(e.target.value as RoleId);
                setHighlightTool(null);
              }}
            >
              {Object.entries(ROLES).map(([k, r]) => (
                <option key={k} value={k}>
                  {r.n}
                </option>
              ))}
            </select>
          </label>
          <div className="av" title={roleMeta.u}>
            {roleMeta.u[0]}
          </div>
        </header>

        <main id="view">
          {page === "home" && (
            <div>
              <div className="hello">
                <div>
                  <h1>Good day, {roleMeta.u}. What would you like to do?</h1>
                  <p>{roleMeta.l}</p>
                </div>
                <div className="flow">
                  <b>1</b>Choose a task
                  <s />
                  <b>2</b>AI does the work
                  <s />
                  <b>3</b>You check it
                  <s />
                  <b>4</b>Download
                </div>
              </div>

              <div className="two">
                <div>
                  <div className="sh">
                    <h2>Pick a task</h2>
                    <span>Your team’s tools come first</span>
                  </div>
                  <div className="tiles">
                    {orderedTools.map((k) => {
                      const t = TOOLS[k];
                      const mine = roleMeta.t.includes(k);
                      return (
                        <button
                          type="button"
                          key={k}
                          className={`tile ${highlightTool === k ? "hl" : ""}`}
                          data-tool={k}
                          onClick={() => navigate(`tool:${k}`)}
                        >
                          <div className="blk">
                            <span
                              className={`chip ${mine ? "dk" : ""}`}
                              style={mine ? undefined : { visibility: "hidden" }}
                            >
                              For your team
                            </span>
                            <ToolGlyph tool={k} />
                          </div>
                          <div className="bd">
                            <h3>{t.n}</h3>
                            <p>{t.d}</p>
                            <div className="meta">
                              <span>{t.min}</span>
                              <b>{t.kind === "wiz" ? "Start guided →" : "Open →"}</b>
                            </div>
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  <div className="ask">
                    <h3>Not sure which task fits? Tell us what you have.</h3>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        setHighlightTool("sub");
                        showToast("Try: Subtitle a video");
                      }}
                    >
                      A finished video with no subtitles
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        setHighlightTool("check");
                        showToast("Try: Check for a re-upload");
                      }}
                    >
                      A clip I’ve never seen before
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        setHighlightTool("reel");
                        showToast("Try: Make a highlight reel");
                      }}
                    >
                      A long video for social media
                    </button>
                  </div>
                </div>

                <div>
                  <div className="sh">
                    <h2>Needs your attention</h2>
                    <span>{reviewItems.length} waiting</span>
                  </div>
                  <div className="card" style={{ marginBottom: 24 }}>
                    {attentionItems.length ? (
                      attentionItems.map((x) => (
                        <div key={x.item_id} className="att" data-tool={x.tool}>
                          <i />
                          <div className="g">
                            <b>{x.video_title}</b>
                            <small>{x.subtitle_label}</small>
                          </div>
                          <button
                            type="button"
                            className="btn sm"
                            onClick={() => {
                              setSelectedReviewId(x.item_id);
                              navigate("review");
                            }}
                          >
                            Review
                          </button>
                        </div>
                      ))
                    ) : (
                      <div className="pad mu">Nothing is waiting. Nice work.</div>
                    )}
                  </div>

                  <div className="sh">
                    <h2>Recent &amp; in progress</h2>
                  </div>
                  <div className="card">
                    {jobs.length === 0 ? (
                      <div className="pad mu">No jobs yet. Pick a tool on the left to start.</div>
                    ) : (
                      jobs.slice(0, 4).map((j) => {
                        const stageVals = Object.values(j.stages || {}).filter(
                          (s) => s.status !== "skipped"
                        );
                        const doneStages = stageVals.filter((s) => s.status === "done").length;
                        const filledDots =
                          j.status === "done" || j.status === "partial"
                            ? STAGE_PROGRESS_TOTAL
                            : Math.min(
                                STAGE_PROGRESS_TOTAL - 1,
                                Math.max(
                                  1,
                                  Math.round(
                                    (doneStages / Math.max(1, stageVals.length)) *
                                      STAGE_PROGRESS_TOTAL
                                  )
                                )
                              );
                        const libEntry = library.find((x) => x.job_id === j.job_id);
                        const tId = (
                          libEntry?.tool_used && libEntry.tool_used in TOOLS
                            ? libEntry.tool_used
                            : "sub"
                        ) as ToolId;
                        return (
                          <div
                            key={j.job_id}
                            className="job"
                            data-tool={tId}
                            style={{ cursor: "pointer" }}
                            onClick={() => {
                              setActiveJobId(j.job_id);
                              navigate("run");
                            }}
                          >
                            <b>{j.video_id}</b>
                            <small>
                              {TOOLS[tId].n} · {j.status}
                            </small>
                            <div className="dots">
                              {Array.from({ length: STAGE_PROGRESS_TOTAL }, (_, i) => (
                                <i key={i} className={i < filledDots ? "on" : ""} />
                              ))}
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {page === "review" && (
            <ReviewQueueView
              apiUrl={apiUrl}
              apiKey={apiKey}
              items={reviewItems}
              selectedId={selectedReviewId}
              onSelect={setSelectedReviewId}
              onRefresh={refreshWorkspace}
              onNavigate={navigate}
              onToast={showToast}
            />
          )}

          {page === "lib" && (
            <LibraryView
              apiUrl={apiUrl}
              library={library}
              onQuickUpload={handleQuickLibraryUpload}
              onOpenJob={(jobId) => {
                setActiveJobId(jobId);
                navigate("run");
              }}
              onLaunchToolOnVideo={(tool, jobId) => {
                setWizard(initWizard(tool, jobId));
                navigate(`tool:${tool}`);
              }}
            />
          )}

          {page === "run" && (
            <ActiveJobView
              apiUrl={apiUrl}
              apiKey={apiKey}
              job={activeJob}
              preview={activePreview}
              manifest={activeManifest}
              onCancelJob={handleCancelJob}
              onManifestUpdated={async () => {
                await refreshActiveJob();
                await refreshWorkspace();
              }}
              onNavigate={navigate}
              onToast={showToast}
            />
          )}

          {page === "guide" && <GuideView onOpenTool={(t) => navigate(`tool:${t}`)} />}

          {page === "tool:find" && (
            <SearchView
              apiUrl={apiUrl}
              apiKey={apiKey}
              jobLookup={videoJobLookup}
              onToast={showToast}
            />
          )}

          {page === "tool:check" && (
            <CheckDuplicateView apiUrl={apiUrl} apiKey={apiKey} onToast={showToast} />
          )}

          {(page === "tool:sub" ||
            page === "tool:dub" ||
            page === "tool:reel" ||
            page === "tool:tags") && (
            <WizardView
              apiUrl={apiUrl}
              wizard={wizard}
              library={library}
              onChange={setWizard}
              onStartJob={handleStartWizardJob}
            />
          )}
        </main>
      </div>

      <div id="toast" className={toastMsg ? "on" : ""} role="status">
        {toastMsg || ""}
      </div>
    </div>
  );
}
