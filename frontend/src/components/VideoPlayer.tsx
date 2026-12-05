"use client";

import Hls from "hls.js";
import { Download } from "lucide-react";
import { useEffect, useRef } from "react";

export interface SubtitleTrack {
  lang: string;
  label: string;
  src: string;
}

interface VideoPlayerProps {
  src: string;
  title: string;
  isHls?: boolean;
  tracks?: SubtitleTrack[];
  activeCaptionLang?: string;
  seekTo?: { time: number; seq: number } | null;
  aspectClass?: string;
  downloadHref?: string;
  downloadLabel?: string;
}

export function VideoPlayer({
  src,
  title,
  isHls = false,
  tracks = [],
  activeCaptionLang = "off",
  seekTo = null,
  aspectClass = "aspect-video",
  downloadHref,
  downloadLabel = "Download",
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !src) return;

    let hls: Hls | null = null;
    if (isHls && Hls.isSupported()) {
      hls = new Hls();
      hls.loadSource(src);
      hls.attachMedia(video);
    } else {
      video.src = src;
    }

    return () => {
      if (hls) {
        hls.destroy();
      }
    };
  }, [src, isHls]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !seekTo) return;
    video.currentTime = Math.max(0, seekTo.time);
    void video.play().catch(() => {
      // Ignore browser autoplay restrictions when seeking programmatically
    });
  }, [seekTo]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const textTracks = video.textTracks;
    for (let i = 0; i < textTracks.length; i += 1) {
      const tr = textTracks[i];
      tr.mode =
        activeCaptionLang !== "off" && tr.language === activeCaptionLang ? "showing" : "disabled";
    }
  }, [activeCaptionLang, tracks, src]);

  return (
    <div className="card" style={{ overflow: "hidden" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "10px 14px",
          borderBottom: "1px solid var(--ln)",
          background: "var(--sf2)",
        }}
      >
        <b style={{ fontSize: 13 }}>{title}</b>
        {downloadHref && (
          <a href={downloadHref} download className="btn sm">
            <Download className="w-3.5 h-3.5" />
            {downloadLabel}
          </a>
        )}
      </div>

      <div
        className={`relative w-full bg-[#15171c] flex items-center justify-center ${aspectClass}`}
        style={{ maxHeight: 460 }}
      >
        <video
          ref={videoRef}
          controls
          crossOrigin="anonymous"
          playsInline
          className="w-full h-full object-contain"
        >
          {tracks.map((t) => (
            <track
              key={t.lang}
              kind="subtitles"
              src={t.src}
              srcLang={t.lang}
              label={t.label}
              default={activeCaptionLang === t.lang}
            />
          ))}
        </video>
      </div>
    </div>
  );
}
