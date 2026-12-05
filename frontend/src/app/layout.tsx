import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "StreamSense Desk — Broadcast & OTT Workbench",
  description:
    "Editorial workbench for OTT subtitles, dubbing, highlight reels, chapters/tags, moment search, and re-upload checks.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link
          href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Hanken+Grotesk:wght@400;500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
