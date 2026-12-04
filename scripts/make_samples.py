"""Cut a short, re-encoded sample clip into data/samples/ for demos and fast runs.

Usage: python scripts/make_samples.py --input big.mp4 --name demo --start 30 --duration 90
Re-encodes (frame-accurate) rather than stream-copying so the cut starts on an exact frame.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path

from streamsense.logging_setup import setup_logging

log = logging.getLogger("make_samples")
MAX_SAMPLE_S = 120.0


def build_cmd(src: Path, dst: Path, start: float, duration: float) -> list[str]:
    """Return the ffmpeg command for an accurate cut (-ss after -i = decode-accurate)."""
    return [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst),
    ]  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--name", default="sample")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=90.0)
    p.add_argument("--out-dir", type=Path, default=Path("data/samples"))
    a = p.parse_args()
    setup_logging()
    if not 0 < a.duration <= MAX_SAMPLE_S:
        p.error(f"--duration must be in (0, {MAX_SAMPLE_S}] seconds")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dst = a.out_dir / f"{a.name}.mp4"
    subprocess.run(build_cmd(a.input, dst, a.start, a.duration), check=True, timeout=600)
    log.info("wrote %s", dst)
    log.info("Reminder: record licence + source URL for this clip in docs/DATASETS.md")


if __name__ == "__main__":
    main()
