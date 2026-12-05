"use client";

import { UploadCloud } from "lucide-react";
import { useRef } from "react";
import { type LibraryItem, type WizToolId, mediaUrls } from "@/lib/api";
import { TOOLS, WIZARD_OPTS, fmtDurationLabel } from "@/lib/desk";
import { RealThumbnail, ToolGlyph } from "./DeskMedia";

export interface WizardState {
  tool: WizToolId;
  step: number;
  sourceMode: "library" | "upload";
  selectedJobId: string | null;
  uploadFile: File | null;
  options: Record<string, unknown>;
  submitting: boolean;
}

interface WizardViewProps {
  apiUrl: string;
  wizard: WizardState;
  library: LibraryItem[];
  onChange: (next: WizardState) => void;
  onStartJob: () => Promise<void>;
}

export function WizardView({
  apiUrl,
  wizard,
  library,
  onChange,
  onStartJob,
}: WizardViewProps) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const t = TOOLS[wizard.tool];
  const optSpecs = WIZARD_OPTS[wizard.tool];
  const selectedLib = library.find((v) => v.job_id === wizard.selectedJobId) || null;

  const chosenVideoLabel =
    wizard.sourceMode === "upload" && wizard.uploadFile
      ? wizard.uploadFile.name
      : selectedLib
        ? selectedLib.video_id
        : "Not chosen yet";

  const canContinue =
    wizard.step === 0
      ? (wizard.sourceMode === "upload" && wizard.uploadFile !== null) ||
        (wizard.sourceMode === "library" && selectedLib !== null)
      : wizard.step === 1
        ? optSpecs.every(
            (o) =>
              o.t !== "multi" ||
              (Array.isArray(wizard.options[o.k]) &&
                (wizard.options[o.k] as unknown[]).length > 0)
          )
        : !wizard.submitting;

  const speedLabel = String(wizard.options.speed || "Fast");
  const estText = selectedLib?.duration_s
    ? speedLabel === "Fast"
      ? `~${Math.max(5, Math.round(selectedLib.duration_s * 0.45 + 4))} sec (Fast mode)`
      : `~${Math.max(10, Math.round(selectedLib.duration_s * 1.1 + 8))} sec`
    : t.min;

  const toggleMulti = (key: string, choice: string) => {
    const curr = Array.isArray(wizard.options[key])
      ? (wizard.options[key] as string[])
      : [];
    const next = curr.includes(choice)
      ? curr.filter((x) => x !== choice)
      : [...curr, choice];
    onChange({
      ...wizard,
      options: { ...wizard.options, [key]: next },
    });
  };

  return (
    <div data-tool={wizard.tool}>
      <div className="hello" style={{ marginBottom: 20 }}>
        <div>
          <h1>{t.n}</h1>
          <p>{t.d}</p>
        </div>
      </div>

      <div className="steps">
        {["Choose a video", "Choose options", "Check and start"].map((label, idx) => {
          const isCurrent = wizard.step === idx;
          const isDone = wizard.step > idx;
          return (
            <div key={label} className={`stp ${isCurrent ? "on" : ""} ${isDone ? "dn" : ""}`}>
              <b>{isDone ? "✓" : idx + 1}</b>
              {label}
            </div>
          );
        })}
      </div>

      <div className="two">
        <div>
          {wizard.step === 0 && (
            <div>
              <div className="og">
                <h4>Which video?</h4>
                <p>Upload a new video or pick one already in your library.</p>
              </div>

              <div
                className="drop"
                style={{
                  marginBottom: 16,
                  cursor: "pointer",
                  borderColor:
                    wizard.sourceMode === "upload" && wizard.uploadFile ? "var(--c)" : undefined,
                  background:
                    wizard.sourceMode === "upload" && wizard.uploadFile
                      ? "color-mix(in srgb, var(--c) 7%, white)"
                      : undefined,
                }}
                onClick={() => fileRef.current?.click()}
              >
                <input
                  ref={fileRef}
                  type="file"
                  accept="video/*,.mp4,.mkv,.mov,.avi,.webm"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    if (f) {
                      onChange({
                        ...wizard,
                        sourceMode: "upload",
                        uploadFile: f,
                        selectedJobId: null,
                      });
                    }
                  }}
                />
                <div style={{ display: "flex", justifyContent: "center", marginBottom: 6 }}>
                  <UploadCloud className="w-6 h-6" />
                </div>
                <b>
                  {wizard.sourceMode === "upload" && wizard.uploadFile
                    ? `Selected: ${wizard.uploadFile.name} (${(
                        wizard.uploadFile.size /
                        (1024 * 1024)
                      ).toFixed(1)} MB)`
                    : "Drop or choose a new video file (MP4, MKV, MOV)"}
                </b>
                <div className="mu" style={{ marginTop: 4 }}>
                  {wizard.uploadFile
                    ? "Click to pick a different file"
                    : "Uploaded straight to your StreamSense workspace"}
                </div>
              </div>

              {library.length > 0 && (
                <>
                  <div className="mu" style={{ fontWeight: 600, marginBottom: 10 }}>
                    Or reuse a video from your library ({library.length})
                  </div>
                  {library.map((v) => {
                    const isSelected =
                      wizard.sourceMode === "library" && wizard.selectedJobId === v.job_id;
                    return (
                      <button
                        type="button"
                        key={v.job_id}
                        className={`opt ${isSelected ? "on" : ""}`}
                        onClick={() =>
                          onChange({
                            ...wizard,
                            sourceMode: "library",
                            selectedJobId: v.job_id,
                          })
                        }
                      >
                        <div className="th">
                          <RealThumbnail
                            src={v.has_thumbnail ? mediaUrls.thumbnail(apiUrl, v.job_id) : null}
                            alt={v.video_id}
                            label={v.video_id}
                          />
                        </div>
                        <div style={{ flex: 1 }}>
                          <b>{v.video_id}</b>
                          <div className="mu">
                            {fmtDurationLabel(v.duration_s)}
                            {v.width && v.height ? ` · ${v.width}×${v.height}` : ""} ·{" "}
                            {v.filename}
                          </div>
                        </div>
                        <span className="rd" />
                      </button>
                    );
                  })}
                </>
              )}
            </div>
          )}

          {wizard.step === 1 &&
            optSpecs.map((o) => (
              <div key={o.k} className="og">
                <h4>{o.l}</h4>
                <p>{o.h}</p>
                {o.t === "tog" ? (
                  <div className="tg">
                    <div className="g">
                      <b>{wizard.options[o.k] ? "On" : "Off"}</b>
                    </div>
                    <button
                      type="button"
                      className="sw"
                      aria-pressed={Boolean(wizard.options[o.k])}
                      aria-label={o.l}
                      onClick={() =>
                        onChange({
                          ...wizard,
                          options: {
                            ...wizard.options,
                            [o.k]: !Boolean(wizard.options[o.k]),
                          },
                        })
                      }
                    />
                  </div>
                ) : (
                  <div className="pl">
                    {(o.c || []).map((choice) => {
                      const pressed =
                        o.t === "multi"
                          ? Array.isArray(wizard.options[o.k]) &&
                            (wizard.options[o.k] as string[]).includes(choice)
                          : wizard.options[o.k] === choice;
                      return (
                        <button
                          type="button"
                          key={choice}
                          aria-pressed={pressed}
                          onClick={() => {
                            if (o.t === "multi") {
                              toggleMulti(o.k, choice);
                            } else {
                              onChange({
                                ...wizard,
                                options: { ...wizard.options, [o.k]: choice },
                              });
                            }
                          }}
                        >
                          {choice}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}

          {wizard.step === 2 && (
            <div>
              <div className="og">
                <h4>Check your choices</h4>
                <p>Nothing starts until you press Start job.</p>
              </div>
              <div className="card" style={{ marginBottom: 18 }}>
                <div className="att" style={{ borderBottom: "1px solid var(--ln)" }}>
                  <div className="g">
                    <small>Video</small>
                    <b>{chosenVideoLabel}</b>
                  </div>
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => onChange({ ...wizard, step: 0 })}
                  >
                    Change
                  </button>
                </div>
                {optSpecs.map((o) => {
                  const val = wizard.options[o.k];
                  const disp =
                    o.t === "tog"
                      ? val
                        ? "Yes"
                        : "No"
                      : Array.isArray(val)
                        ? val.join(", ") || "None"
                        : String(val);
                  return (
                    <div key={o.k} className="att">
                      <div className="g">
                        <small>{o.l}</small>
                        <b>{disp}</b>
                      </div>
                      <button
                        type="button"
                        className="btn sm"
                        onClick={() => onChange({ ...wizard, step: 1 })}
                      >
                        Change
                      </button>
                    </div>
                  );
                })}
              </div>
              <div className="note">
                <b>What happens next:</b> only the required AI stages run for this task, anything
                uncertain goes to your Review queue, and you download real output files when ready.
              </div>
            </div>
          )}

          <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
            {wizard.step > 0 && (
              <button
                type="button"
                className="btn"
                disabled={wizard.submitting}
                onClick={() => onChange({ ...wizard, step: wizard.step - 1 })}
              >
                Back
              </button>
            )}
            <button
              type="button"
              className="btn c"
              disabled={!canContinue}
              onClick={() => {
                if (wizard.step < 2) {
                  onChange({ ...wizard, step: wizard.step + 1 });
                } else {
                  void onStartJob();
                }
              }}
            >
              {wizard.step === 2 ? (wizard.submitting ? "Starting…" : "Start job") : "Continue"}
            </button>
          </div>
        </div>

        <div className="card side">
          <div className="blk" style={{ height: 72 }}>
            <span />
            <div style={{ width: 44, height: 44 }}>
              <ToolGlyph tool={wizard.tool} />
            </div>
          </div>
          <div className="bd">
            <h3 style={{ marginBottom: 14, fontSize: 20 }}>What you’ll get</h3>
            <dl>
              <div>
                <dt>Result</dt>
                <dd>{t.out}</dd>
              </div>
              <div>
                <dt>Speed & estimate</dt>
                <dd>{estText}</dd>
              </div>
              <div>
                <dt>Usually used by</dt>
                <dd>{t.who}</dd>
              </div>
              <div>
                <dt>Video</dt>
                <dd style={{ wordBreak: "break-word" }}>{chosenVideoLabel}</dd>
              </div>
            </dl>
          </div>
        </div>
      </div>
    </div>
  );
}
