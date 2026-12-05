"use client";

import { UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import { type LibraryItem, type WizToolId, mediaUrls } from "@/lib/api";
import { fmtDurationLabel } from "@/lib/desk";
import { RealThumbnail } from "./DeskMedia";

interface LibraryViewProps {
  apiUrl: string;
  library: LibraryItem[];
  onQuickUpload: (file: File) => Promise<void>;
  onOpenJob: (jobId: string) => void;
  onLaunchToolOnVideo: (tool: WizToolId, jobId: string) => void;
}

export function LibraryView({
  apiUrl,
  library,
  onQuickUpload,
  onOpenJob,
  onLaunchToolOnVideo,
}: LibraryViewProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      await onQuickUpload(file);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  return (
    <div>
      <div className="hello" style={{ marginBottom: 22 }}>
        <div>
          <h1>Video library</h1>
          <p>Everything you’ve uploaded, and what has been made from it.</p>
        </div>
        <div>
          <input
            ref={inputRef}
            type="file"
            accept="video/*,.mp4,.mkv,.mov,.avi,.webm"
            style={{ display: "none" }}
            onChange={(e) => void handleFile(e)}
          />
          <button
            type="button"
            className="btn dark"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
          >
            <UploadCloud className="w-4 h-4" />
            {uploading ? "Uploading…" : "Upload video"}
          </button>
        </div>
      </div>

      <div className="card" style={{ overflowX: "auto" }}>
        {library.length === 0 ? (
          <div className="pad empty">
            <h2>No videos yet</h2>
            <p className="mu">Upload a video here or start any tool from Home.</p>
          </div>
        ) : (
          <table className="desk-table">
            <thead>
              <tr>
                <th>Video</th>
                <th>Length</th>
                <th>Status</th>
                <th>Download & Open</th>
              </tr>
            </thead>
            <tbody>
              {library.map((v) => {
                const isRunning = v.status === "queued" || v.status === "running";
                const statusTag = isRunning
                  ? { cls: "run", label: "In progress" }
                  : v.status === "cancelled"
                    ? { cls: "", label: "Cancelled" }
                    : v.status === "failed"
                      ? { cls: "bad", label: "Failed" }
                      : v.pending_reviews > 0
                        ? { cls: "run", label: `Waiting review (${v.pending_reviews})` }
                        : { cls: "ok", label: "Ready" };

                return (
                  <tr key={v.job_id}>
                    <td>
                      <div className="vt">
                        <div className="th">
                          <RealThumbnail
                            src={v.has_thumbnail ? mediaUrls.thumbnail(apiUrl, v.job_id) : null}
                            alt={v.video_id}
                            label={v.video_id}
                          />
                        </div>
                        <div>
                          <b>{v.video_id}</b>
                          <div className="mu" style={{ fontSize: 12.5 }}>
                            {v.filename}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td>{fmtDurationLabel(v.duration_s)}</td>
                    <td>
                      <span className={`tag ${statusTag.cls}`}>{statusTag.label}</span>
                    </td>
                    <td>
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="btn sm dark"
                          onClick={() => onOpenJob(v.job_id)}
                        >
                          Open
                        </button>
                        {v.subtitle_langs.length > 0 && (
                          <a
                            href={mediaUrls.subtitle(apiUrl, v.job_id, v.subtitle_langs[0], "srt")}
                            download
                            className="btn sm"
                          >
                            Subtitles
                          </a>
                        )}
                        {v.dub_langs.length > 0 && (
                          <a
                            href={mediaUrls.dubbed(apiUrl, v.job_id, v.dub_langs[0])}
                            download
                            className="btn sm"
                          >
                            Dub
                          </a>
                        )}
                        {v.has_highlights && (
                          <a
                            href={mediaUrls.highlights(apiUrl, v.job_id, "landscape")}
                            download
                            className="btn sm"
                          >
                            Reel
                          </a>
                        )}
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => onLaunchToolOnVideo("sub", v.job_id)}
                        >
                          + Subtitle
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
