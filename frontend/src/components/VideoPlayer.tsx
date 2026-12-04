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
      // Ignore autoplay blocks on programmatic seek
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
    <div className="flex flex-col rounded-xl border border-[#232a3b] bg-[#0e121b] overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-[#232a3b] bg-[#121724]">
        <span className="text-xs font-semibold tracking-wide text-slate-200 uppercase">
          {title}
        </span>
        {downloadHref && (
          <a
            href={downloadHref}
            download
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-800 hover:bg-slate-700 px-2.5 py-1 text-xs font-medium text-slate-200 transition"
          >
            <Download className="w-3.5 h-3.5" />
            {downloadLabel}
          </a>
        )}
      </div>

      <div className={`relative w-full bg-black flex items-center justify-center ${aspectClass}`}>
        <video
          ref={videoRef}
          controls
          crossOrigin="anonymous"
          playsInline
          className="h-full w-full object-contain"
        >
          {tracks.map((tr) => (
            <track
              key={tr.lang}
              kind="subtitles"
              src={tr.src}
              srcLang={tr.lang}
              label={tr.label}
              default={activeCaptionLang === tr.lang}
            />
          ))}
        </video>
      </div>
    </div>
  );
}
