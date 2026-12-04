import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "StreamSense Studio — OTT Video Intelligence & Editor",
  description:
    "Internal OTT workbench for video shot editing, 9:16 reframing, multilingual subtitles, and search.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#090b10] text-slate-100 antialiased">{children}</body>
    </html>
  );
}
