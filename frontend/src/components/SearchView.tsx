"use client";

import { useState } from "react";
import { type SearchHit, mediaUrls, searchClips } from "@/lib/api";
import { fmtClock } from "@/lib/desk";
import { RealThumbnail } from "./DeskMedia";
import { VideoPlayer } from "./VideoPlayer";

interface SearchViewProps {
  apiUrl: string;
  apiKey: string;
  jobLookup: Record<string, string>; // video_id -> latest job_id
  onToast: (msg: string) => void;
}

export function SearchView({ apiUrl, apiKey, jobLookup, onToast }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [activeHit, setActiveHit] = useState<{ hit: SearchHit; jobId: string; seq: number } | null>(
    null
  );

  const runSearch = async (qStr: string) => {
    const trimmed = qStr.trim();
    if (!trimmed) {
      setHits([]);
      setHasSearched(false);
      return;
    }
    setSearching(true);
    setHasSearched(true);
    try {
      const res = await searchClips(apiUrl, trimmed, 12, apiKey);
      setHits(res);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  };

  return (
    <div data-tool="find">
      <div className="hello" style={{ marginBottom: 22 }}>
        <div>
          <h1>Find a moment</h1>
          <p>
            Describe what you’re looking for, like “player celebrating in stadium”. Results show the
            video and exact timestamp.
          </p>
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runSearch(query);
        }}
        style={{ display: "flex", gap: 10 }}
      >
        <input
          type="text"
          className="desk-input"
          placeholder="Describe a scene and press Enter…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button type="submit" className="btn c" disabled={searching || !query.trim()}>
          {searching ? "Searching…" : "Search"}
        </button>
      </form>

      {activeHit && (
        <div style={{ marginTop: 20 }}>
          <VideoPlayer
            src={mediaUrls.source(apiUrl, activeHit.jobId)}
            title={`${activeHit.hit.video_id} · Shot ${activeHit.hit.shot_id + 1} (${fmtClock(
              activeHit.hit.start_s
            )})`}
            seekTo={{ time: activeHit.hit.start_s, seq: activeHit.seq }}
          />
        </div>
      )}

      {hits.length > 0 ? (
        <div className="rs">
          {hits.map((h) => {
            const jobId = jobLookup[h.video_id] || "";
            const desc = String(
              h.metadata?.description || h.metadata?.transcript || `Shot ${h.shot_id + 1}`
            );
            const pct = Math.max(12, Math.min(100, Math.round(h.score * 100)));
            return (
              <div
                key={h.point_id}
                className="card rc"
                onClick={() => {
                  if (jobId) {
                    setActiveHit({ hit: h, jobId, seq: Date.now() });
                  } else {
                    onToast(`Matched at ${fmtClock(h.start_s)} in ${h.video_id}`);
                  }
                }}
              >
                <div className="th">
                  <RealThumbnail
                    src={jobId ? mediaUrls.shotFrame(apiUrl, jobId, h.shot_id) : null}
                    alt={desc}
                    label={h.video_id}
                  />
                  <span>{fmtClock(h.start_s)}</span>
                </div>
                <div className="bd">
                  <b>{desc.slice(0, 72)}</b>
                  <div className="mu" style={{ margin: "2px 0 8px" }}>
                    {h.video_id} · {fmtClock(h.start_s)}–{fmtClock(h.end_s)}
                  </div>
                  <div className="bar">
                    <i style={{ width: `${pct}%` }} />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      ) : hasSearched && !searching ? (
        <div className="card pad empty" style={{ marginTop: 20 }}>
          <h2>No matching moments yet</h2>
          <p className="mu">
            Index a video with “Add chapters and tags” (or run Search indexing) first, then search by
            scene, speech, or keywords.
          </p>
        </div>
      ) : null}
    </div>
  );
}
