"use client";

import { useEffect, useState } from "react";
import type { ToolId } from "@/lib/api";

/**
 * Custom StreamSense emblem SVG: dual broadcast wave ribbons flanking a central
 * precision aperture spark. Designed specifically to avoid any play-triangle / YouTube look.
 */
export function BrandMark() {
  return (
    <span
      aria-hidden="true"
      style={{
        width: 30,
        height: 30,
        borderRadius: 8,
        background: "#ffffff",
        display: "grid",
        placeItems: "center",
        flex: "none",
      }}
    >
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
        <path
          d="M4.5 16.5C4.5 11.2 8.5 7.5 13.8 7.5"
          stroke="#15171c"
          strokeWidth="2.3"
          strokeLinecap="round"
        />
        <path
          d="M19.5 7.5C19.5 12.8 15.5 16.5 10.2 16.5"
          stroke="#15171c"
          strokeWidth="2.3"
          strokeLinecap="round"
        />
        <rect
          x="10.2"
          y="10.2"
          width="3.6"
          height="3.6"
          rx="1"
          transform="rotate(45 12 12)"
          fill="#2f5fd0"
        />
      </svg>
    </span>
  );
}

export function ToolGlyph({ tool }: { tool: ToolId }) {
  switch (tool) {
    case "sub":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <rect x="8" y="14" width="48" height="36" rx="5" />
          <path d="M16 36h14M34 36h14M16 43h22" />
        </svg>
      );
    case "dub":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <path d="M10 32v0M18 22v20M26 14v36M34 24v16M42 18v28M50 26v12" />
        </svg>
      );
    case "reel":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <rect x="19" y="6" width="26" height="52" rx="6" />
          <path d="M27 25l12 7-12 7z" />
        </svg>
      );
    case "tags":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <path d="M8 12h24l22 22-20 20L12 32z" />
          <circle cx="22" cy="22" r="3" />
        </svg>
      );
    case "find":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <rect x="6" y="12" width="34" height="26" rx="4" />
          <circle cx="42" cy="38" r="9" />
          <path d="M49 45l9 9" />
        </svg>
      );
    case "check":
      return (
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <path d="M14 40c0-12 8-20 18-20s18 8 18 20M22 44c0-8 4-14 10-14s10 6 10 14M32 36v14" />
        </svg>
      );
  }
}

export function NavIcon({ name }: { name: "home" | "rev" | "lib" | "hp" }) {
  const paths: Record<typeof name, string> = {
    home: "M4 11l8-7 8 7v9H4z",
    rev: "M5 12l5 5 9-10",
    lib: "M4 5h6v6H4zM14 5h6v6h-6zM4 15h6v4H4zM14 15h6v4h-6z",
    hp: "M12 17v.5M9.5 9.5a2.5 2.5 0 115 0c0 2-2.5 2-2.5 4",
  };
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  );
}

export function RealThumbnail({
  src,
  alt,
  label,
}: {
  src?: string | null;
  alt: string;
  label?: string;
}) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (!src || failed) {
    return (
      <div
        style={{
          width: "100%",
          height: "100%",
          background: "linear-gradient(135deg, #27344f 0%, #182032 100%)",
          display: "grid",
          placeItems: "center",
          color: "#dbe2f0",
          fontSize: 11,
          fontWeight: 700,
          letterSpacing: "0.04em",
          padding: 6,
          textAlign: "center",
        }}
      >
        {(label || alt || "VIDEO").slice(0, 14).toUpperCase()}
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      onError={() => setFailed(true)}
      style={{
        width: "100%",
        height: "100%",
        objectFit: "cover",
        display: "block",
      }}
    />
  );
}
