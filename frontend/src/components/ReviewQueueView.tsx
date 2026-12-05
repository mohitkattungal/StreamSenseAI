"use client";

import { useEffect, useRef, useState } from "react";
import { type ReviewItem, actOnReviewItem, mediaUrls } from "@/lib/api";
import { TOOLS, countCueMetrics, fmtClock } from "@/lib/desk";

interface ReviewQueueViewProps {
  apiUrl: string;
  apiKey: string;
  items: ReviewItem[];
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  onRefresh: () => Promise<void>;
  onNavigate: (page: string) => void;
  onToast: (msg: string) => void;
}

export function ReviewQueueView({
  apiUrl,
  apiKey,
  items,
  selectedId,
  onSelect,
  onRefresh,
  onNavigate,
  onToast,
}: ReviewQueueViewProps) {
  const current = items.find((i) => i.item_id === selectedId) || items[0] || null;
  const [draftText, setDraftText] = useState<string>("");
  const [busy, setBusy] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (current) {
      setDraftText(current.text);
      if (videoRef.current) {
        videoRef.current.currentTime = current.timestamp_s || 0;
      }
    }
  }, [current?.item_id]);

  const handleAction = async (
    action: "approve" | "redo" | "remove" | "duplicate" | "keep_both" | "skip"
  ) => {
    if (!current) return;
    setBusy(true);
    try {
      await actOnReviewItem(
        apiUrl,
        current.job_id,
        current.item_id,
        action,
        current.kind === "cue" || current.kind === "dub" ? draftText : undefined,
        apiKey
      );
      if (action === "skip") {
        onToast("Skipped. Moved to end of queue.");
      } else if (action === "redo") {
        onToast("Shortened & refreshed for another check.");
      } else {
        onToast("Saved to disk and cleared from queue.");
      }
      await onRefresh();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed to save review action");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="hello" style={{ marginBottom: 22 }}>
        <div>
          <h1>Review queue</h1>
          <p>The AI did the first pass. These are the places where a person should decide.</p>
        </div>
      </div>

      <div className="rev">
        {/* Queue List */}
        <div className="card q">
          {items.length ? (
            items.map((it) => (
              <button
                type="button"
                key={it.item_id}
                data-tool={it.tool}
                className={`qi ${current?.item_id === it.item_id ? "on" : ""}`}
                onClick={() => onSelect(it.item_id)}
              >
                <div className="scene" style={{ width: 72, flex: "none", borderRadius: 8 }}>
                  <img
                    src={mediaUrls.thumbnail(apiUrl, it.job_id)}
                    alt={it.video_title}
                    style={{ width: "100%", height: "100%", objectFit: "cover" }}
                  />
                </div>
                <div>
                  <b>{it.video_title}</b>
                  <small>{it.subtitle_label}</small>
                </div>
              </button>
            ))
          ) : (
            <div className="pad mu">Empty. Nothing needs you.</div>
          )}
        </div>

        {/* Review Editor Panel */}
        {!current ? (
          <div className="card pad empty">
            <h2>You’re all caught up</h2>
            <p className="mu">Nothing is waiting for a person right now.</p>
            <button
              type="button"
              className="btn dark"
              style={{ marginTop: 12 }}
              onClick={() => onNavigate("home")}
            >
              Back to Home
            </button>
          </div>
        ) : (
          <div className="card pad" data-tool={current.tool}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                marginBottom: 18,
                flexWrap: "wrap",
              }}
            >
              <span className="tag">{TOOLS[current.tool]?.n || current.tool}</span>
              <b>{current.video_title}</b>
              <span className="mu">
                · {current.subtitle_label} · {fmtClock(current.timestamp_s)}
              </span>
              <span className="grow" />

              {current.kind === "dup" ? (
                <>
                  <button
                    type="button"
                    className="btn c"
                    disabled={busy}
                    onClick={() => void handleAction("duplicate")}
                  >
                    Mark as duplicate
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={busy}
                    onClick={() => void handleAction("keep_both")}
                  >
                    Keep both
                  </button>
                </>
              ) : current.kind === "tag" ? (
                <>
                  <button
                    type="button"
                    className="btn c"
                    disabled={busy}
                    onClick={() => void handleAction("approve")}
                  >
                    Keep the tag
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={busy}
                    onClick={() => void handleAction("remove")}
                  >
                    Remove the tag
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn c"
                    disabled={busy}
                    onClick={() => void handleAction("approve")}
                  >
                    Approve & save
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={busy}
                    onClick={() => void handleAction("redo")}
                  >
                    Auto-shorten line
                  </button>
                </>
              )}
              <button
                type="button"
                className="btn"
                disabled={busy}
                onClick={() => void handleAction("skip")}
              >
                Skip
              </button>
            </div>

            <div className="rvb">
              <div style={{ maxWidth: 560 }}>
                <div className="scene">
                  <video
                    ref={videoRef}
                    src={mediaUrls.source(apiUrl, current.job_id)}
                    controls
                    playsInline
                    style={{ width: "100%", height: "100%", objectFit: "contain" }}
                  />
                  {(current.kind === "cue" || current.kind === "dub") && (
                    <div className="cap">{draftText}</div>
                  )}
                </div>
              </div>

              <div>
                <div className="note">
                  <b>Why this is here:</b> {current.reason}
                </div>

                {(current.kind === "cue" || current.kind === "dub") && (
                  <>
                    <h4 style={{ margin: "0 0 8px" }}>Edit the text (saves to SRT & WebVTT)</h4>
                    <textarea
                      className="desk-area"
                      rows={3}
                      value={draftText}
                      onChange={(e) => setDraftText(e.target.value)}
                    />
                    {(() => {
                      const m = countCueMetrics(draftText, current.duration_s);
                      const rows: Array<[boolean, string, string]> = [
                        [m.ok[0], "Line length", `${m.mx} of 42 characters`],
                        [m.ok[1], "Number of lines", `${m.n} of 2`],
                        [
                          m.ok[2],
                          "Reading speed",
                          `${m.cps.toFixed(1)} of 17 characters per second`,
                        ],
                      ];
                      return (
                        <div>
                          {rows.map(([ok, label, sub]) => (
                            <div key={label} className={`chk ${ok ? "ok" : "no"}`}>
                              <i>{ok ? "✓" : "!"}</i>
                              {label}
                              <small>{sub}</small>
                            </div>
                          ))}
                        </div>
                      );
                    })()}
                  </>
                )}

                {current.kind === "dup" && (
                  <div className="chk ok">
                    <i>✓</i>Audio similarity
                    <small>
                      {current.similarity_score
                        ? `${Math.round(current.similarity_score * 100)}%`
                        : "Matched"}{" "}
                      · vs {current.candidate_video_id}
                    </small>
                  </div>
                )}

                {current.kind === "tag" && (
                  <div>
                    <h4 style={{ margin: "0 0 8px" }}>Suggested tag</h4>
                    <div className="pl" style={{ marginBottom: 12 }}>
                      <span className="tag" style={{ fontSize: 15, padding: "6px 14px" }}>
                        {current.tag_name || current.text}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
