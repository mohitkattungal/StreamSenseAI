"""End-to-end CPU/GPU stage latency & Real-Time Factor (RTF) benchmark."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import soundfile as sf
import torch

from eval._metrics_io import DEFAULT_METRICS_PATH, update_metrics_json
from streamsense.config import REPO_ROOT, load_config
from streamsense.io.ffmpeg_ops import run_ffmpeg
from streamsense.logging_setup import setup_logging
from streamsense.pipeline.orchestrator import run_pipeline
from streamsense.schemas import PipelineOptions
from streamsense.search.index import FaissStore

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("eval_latency")


def _make_latency_clip(out_path: Path, dur_s: float = 6.0, fps: int = 25) -> Path:
    raw_vid = out_path.with_name("lat_raw.mp4")
    wav_path = out_path.with_name("lat_aud.wav")
    w, h = 640, 360
    total_frames = int(dur_s * fps)

    writer = cv2.VideoWriter(
        str(raw_vid),
        cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
        float(fps),
        (w, h),
    )
    try:
        for f in range(total_frames):
            shot = 0 if f < total_frames // 2 else 1
            frame = np.full((h, w, 3), 25 if shot == 0 else 75, dtype=np.uint8)
            cx = 120 + (f * 5) % (w - 200)
            cv2.rectangle(frame, (cx, 90), (cx + 80, 270), (60, 210, 240), -1)
            writer.write(frame)
    finally:
        writer.release()

    sr = 16000
    t = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(wav_path), audio, sr)

    run_ffmpeg(
        [
            "-i",
            str(raw_vid),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_path),
        ]
    )
    raw_vid.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    return out_path


def _plot_latency(stage_times: dict[str, float], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    names = list(stage_times.keys())
    vals = [stage_times[n] for n in names]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bars = ax.barh(names, vals, color="#2563eb")
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_title("StreamSense AI End-to-End Stage Latency (6.0 s 360p clip)")
    for b, v in zip(bars, vals, strict=True):
        ax.text(v + 0.05, b.get_y() + b.get_height() / 2.0, f"{v:.2f}s", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def evaluate_latency(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Time every stage of ``run_pipeline`` on a 6.0 s A/V clip and save latency plot."""
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cfg_bench = cfg.model_copy(
            update={
                "paths": cfg.paths.model_copy(update={"cache_dir": tmp_dir / ".cache"}),
                "speech": cfg.speech.model_copy(update={"asr_model": "tiny"}),
                "highlights": cfg.highlights.model_copy(update={"target_duration_s": 4.0}),
            }
        )
        clip = _make_latency_clip(tmp_dir / "latency_6s.mp4", dur_s=6.0)
        opts = PipelineOptions(
            run_vision=True,
            run_audio_separation=False,
            run_speech=True,
            run_dubbing=False,
            subtitle_langs=["en"],
            run_vlm=True,
            run_search_index=True,
            run_highlights=True,
            run_transcode=False,
            use_cache=False,
        )
        manifest = run_pipeline(
            clip,
            tmp_dir / "pipe_out",
            job_id="latency_bench",
            options=opts,
            cfg=cfg_bench,
            vector_store=FaissStore(use_hnsw=False),
        )

    stage_times = {
        name: round(rec.elapsed_s, 3)
        for name, rec in manifest.stages.items()
        if rec.status.value == "done"
    }
    media_dur_s = manifest.media_info.duration_s if manifest.media_info else 6.0
    total_s = round(manifest.total_elapsed_s, 3)
    rtf = round(total_s / max(media_dur_s, 0.1), 3)

    fig_path = REPO_ROOT / "reports" / "figures" / "stage_latency.png"
    _plot_latency(stage_times, fig_path)

    payload: dict[str, Any] = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "asr_model": "tiny",
        "media_duration_s": round(media_dur_s, 3),
        "total_elapsed_s": total_s,
        "end_to_end_rtf": rtf,
        "stage_elapsed_s": stage_times,
        "figure_path": str(fig_path.relative_to(REPO_ROOT).as_posix()),
    }
    update_metrics_json("latency", payload, path=metrics_path)
    return payload


def main() -> None:
    setup_logging("INFO")
    payload = evaluate_latency()
    print("\n=== End-to-End Pipeline Latency (6.0 s clip) ===")
    print(
        f"Device: {payload['device']} | Total: {payload['total_elapsed_s']:.2f}s | "
        f"RTF: {payload['end_to_end_rtf']:.3f}x"
    )
    for stage, sec in payload["stage_elapsed_s"].items():
        print(f"  {stage:<14}: {sec:>6.3f}s")


if __name__ == "__main__":
    main()
