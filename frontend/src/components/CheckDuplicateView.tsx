"use client";

import { useRef, useState } from "react";
import { type DuplicateMatch, checkDuplicateFile } from "@/lib/api";

interface CheckDuplicateViewProps {
  apiUrl: string;
  apiKey: string;
  onToast: (msg: string) => void;
}

export function CheckDuplicateView({ apiUrl, apiKey, onToast }: CheckDuplicateViewProps) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [status, setStatus] = useState<"idle" | "busy" | "done">("idle");
  const [filename, setFilename] = useState<string>("");
  const [matches, setMatches] = useState<DuplicateMatch[]>([]);

  const handleFile = async (file: File) => {
    setFilename(file.name);
    setStatus("busy");
    setMatches([]);
    try {
      const res = await checkDuplicateFile(apiUrl, file, apiKey);
      setMatches(res);
      setStatus("done");
    } catch (err) {
      setStatus("idle");
      onToast(err instanceof Error ? err.message : "Duplicate check failed");
    }
  };

  const topMatch = matches[0] || null;
  const pct = topMatch ? Math.round(topMatch.combined_score * 100) : 0;

  return (
    <div data-tool="check">
      <div className="hello" style={{ marginBottom: 22 }}>
        <div>
          <h1>Check for a re-upload</h1>
          <p>
            Drop a short audio or video clip (even 5–10 seconds). We compare its audio constellation
            landmarks against everything already held in your library.
          </p>
        </div>
      </div>

      <div className="two">
        <div className={`card pad ${status === "busy" ? "busy" : ""}`}>
          <div
            className="drop"
            style={{ cursor: "pointer" }}
            onClick={() => fileRef.current?.click()}
          >
            <input
              ref={fileRef}
              type="file"
              accept="audio/*,video/*,.wav,.mp3,.flac,.mp4,.mkv,.mov"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
                e.target.value = "";
              }}
            />
            <b>{filename || "Drop an audio or video clip here"}</b>
            <div className="mu" style={{ margin: "4px 0 14px" }}>
              or choose a WAV / MP3 / MP4 clip from your computer
            </div>
            <button type="button" className="btn c">
              {status === "busy" ? "Scanning…" : "Choose & check clip"}
            </button>
          </div>

          <div className="wv">
            {Array.from({ length: 72 }, (_, i) => {
              const matchedBand = Boolean(topMatch && i > 24 && i < 48);
              return (
                <i
                  key={i}
                  className={matchedBand ? "m" : ""}
                  style={{
                    height: `${18 + Math.abs(Math.sin(i * 0.5) * Math.cos(i * 0.13)) * 80}%`,
                  }}
                />
              );
            })}
          </div>

          <div className="mu">
            {status === "idle"
              ? "No clip checked yet."
              : status === "busy"
                ? "Comparing audio landmarks against workspace fingerprint database…"
                : topMatch
                  ? "The highlighted landmarks matched an existing library track."
                  : "Finished scanning. No matching track found in library."}
          </div>
        </div>

        <div className="card pad">
          {status === "done" && topMatch ? (
            <div>
              <span className={`tag ${topMatch.is_duplicate ? "bad" : "run"}`}>
                {topMatch.is_duplicate ? "Match found" : "Possible overlap"}
              </span>
              <h3 style={{ margin: "10px 0 4px", fontSize: 22 }}>
                {topMatch.candidate_video_id}
              </h3>
              <p className="mu" style={{ margin: "0 0 16px" }}>
                Already in your library
              </p>
              <dl style={{ margin: 0, display: "grid", gap: 12 }}>
                <div>
                  <small className="mu">Combined similarity</small>
                  <div>
                    <b>{pct}% match</b>
                  </div>
                </div>
                <div>
                  <small className="mu">Landmark hits</small>
                  <div>
                    <b>{topMatch.audio_score}</b> aligned audio landmark pairs
                  </div>
                </div>
              </dl>
              <div className="note" style={{ marginTop: 16 }}>
                {topMatch.is_duplicate
                  ? "This clip is likely a duplicate re-upload. Verify rights before publishing again."
                  : "Partial audio overlap detected. Open Video library to compare."}
              </div>
            </div>
          ) : status === "done" ? (
            <div>
              <span className="tag ok">Clean · No duplicate</span>
              <h3 style={{ margin: "10px 0 4px", fontSize: 22 }}>No matching upload</h3>
              <p className="mu">
                Your audio clip did not match any fingerprint currently stored in the catalogue.
              </p>
            </div>
          ) : (
            <div>
              <h3 style={{ fontSize: 20 }}>Result</h3>
              <p className="mu">The closest match will appear here.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
