"""Batched YOLOv8 object detection, Parquet persistence, and PyTorch vs ONNX CPU benchmark.

Why this design:
    * Processing every frame of a 1080p stream on CPU is unnecessarily slow for OTT
      metadata; running batched inference on the 480p proxy with ``frame_stride`` (e.g.
      every 3rd frame) cuts CPU cost by ~3x while retaining shot-level object signals.
    * Saving detections to Apache Parquet gives typed, columnar, compressed storage
      that pandas/DuckDB/eval scripts can slice cleanly without re-running inference.
    * Benchmarking PyTorch ``.pt`` against exported ONNX Runtime quantifies the exact
      CPU speedup (graph fusion + runtime optimisation) on the student's machine.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from streamsense.config import REPO_ROOT
from streamsense.schemas import Detection

log = logging.getLogger(__name__)


def ensure_vision_cache_env() -> None:
    """Point Ultralytics and Matplotlib cache dirs into the workspace ``.cache/`` folder."""
    cache_root = REPO_ROOT / ".cache"
    yolo_dir = cache_root / "ultralytics"
    mpl_dir = cache_root / "matplotlib"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_dir))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'`` to ``'cuda:0'`` when CUDA is available, else ``'cpu'``."""
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def detect_video(
    video_path: str | Path,
    *,
    weights: str | Path = "yolov8n.pt",
    conf: float = 0.35,
    iou: float = 0.5,
    frame_stride: int = 3,
    batch_size: int = 8,
    imgsz: int = 640,
    device: str = "auto",
) -> list[Detection]:
    """Run batched YOLOv8 inference over ``video_path`` every ``frame_stride`` frames."""
    ensure_vision_cache_env()
    from ultralytics import YOLO

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

    resolved_device = resolve_device(device)
    model = YOLO(str(weights), task="detect")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {src}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    detections: list[Detection] = []
    batch_frames: list[np.ndarray] = []
    batch_indices: list[int] = []

    def _flush_batch() -> None:
        if not batch_frames:
            return
        results = model.predict(
            batch_frames,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=resolved_device,
            verbose=False,
        )
        for frame_idx, res in zip(batch_indices, results, strict=True):
            t_sec = round(frame_idx / fps, 4)
            names: dict[int, str] = res.names or {}
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
                detections.append(
                    Detection(
                        frame=frame_idx,
                        t=t_sec,
                        cls_id=int(cid),
                        cls=str(names.get(int(cid), str(cid))),
                        conf=round(float(score), 4),
                        xyxy=(
                            round(float(box[0]), 2),
                            round(float(box[1]), 2),
                            round(float(box[2]), 2),
                            round(float(box[3]), 2),
                        ),
                    )
                )
        batch_frames.clear()
        batch_indices.clear()

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                batch_frames.append(frame)
                batch_indices.append(frame_idx)
                if len(batch_frames) >= batch_size:
                    _flush_batch()
            frame_idx += 1
        _flush_batch()
    finally:
        cap.release()

    log.info(
        "Detected %d objects across %d frames (stride=%d, device=%s, weights=%s)",
        len(detections),
        frame_idx,
        frame_stride,
        resolved_device,
        weights,
    )
    return detections


def detections_to_dataframe(detections: list[Detection]) -> pd.DataFrame:
    """Convert :class:`Detection` list into a flat columnar DataFrame."""
    if not detections:
        return pd.DataFrame(columns=["frame", "t", "cls_id", "cls", "conf", "x1", "y1", "x2", "y2"])
    rows = [
        {
            "frame": d.frame,
            "t": d.t,
            "cls_id": d.cls_id,
            "cls": d.cls,
            "conf": d.conf,
            "x1": d.xyxy[0],
            "y1": d.xyxy[1],
            "x2": d.xyxy[2],
            "y2": d.xyxy[3],
        }
        for d in detections
    ]
    return pd.DataFrame(rows)


def save_detections_parquet(detections: list[Detection], out_path: str | Path) -> Path:
    """Write detections to an Apache Parquet file."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = detections_to_dataframe(detections)
    df.to_parquet(dst, index=False)
    return dst


def load_detections_parquet(path: str | Path) -> list[Detection]:
    """Load detections from a Parquet file into validated :class:`Detection` objects."""
    df = pd.read_parquet(Path(path))
    return [
        Detection(
            frame=int(row["frame"]),
            t=float(row["t"]),
            cls_id=int(row["cls_id"]),
            cls=str(row["cls"]),
            conf=float(row["conf"]),
            xyxy=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        )
        for row in df.to_dict(orient="records")
    ]


def benchmark_onnx_vs_pytorch(
    pt_weights: str | Path,
    onnx_path: str | Path,
    *,
    imgsz: int = 640,
    warmup: int = 3,
    runs: int = 20,
) -> dict[str, dict[str, float]]:
    """Measure CPU single-image inference latency for PyTorch ``.pt`` vs ONNX Runtime."""
    ensure_vision_cache_env()
    import onnxruntime as ort
    from ultralytics import YOLO

    pt_file = Path(pt_weights)
    onnx_file = Path(onnx_path)
    if not pt_file.exists():
        raise FileNotFoundError(f"PyTorch weights not found: {pt_file}")
    if not onnx_file.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")

    rng = np.random.default_rng(42)
    dummy_bgr = rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)
    dummy_nchw = (dummy_bgr[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)) / 255.0

    pt_model = YOLO(str(pt_file), task="detect")
    for _ in range(warmup):
        pt_model.predict(dummy_bgr, imgsz=imgsz, device="cpu", verbose=False)

    pt_times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        pt_model.predict(dummy_bgr, imgsz=imgsz, device="cpu", verbose=False)
        pt_times_ms.append((time.perf_counter() - t0) * 1000.0)

    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(str(onnx_file), sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {input_name: dummy_nchw})

    ort_times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy_nchw})
        ort_times_ms.append((time.perf_counter() - t0) * 1000.0)

    def _stats(samples: list[float]) -> dict[str, Any]:
        arr = np.asarray(samples, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return {
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        }

    pt_summary = _stats(pt_times_ms)
    ort_summary = _stats(ort_times_ms)
    speedup = round(pt_summary["mean_ms"] / max(ort_summary["mean_ms"], 1e-6), 2)
    log.info(
        "CPU latency (%dx%d, n=%d): PyTorch=%.2f ms (%.1f FPS) | ONNX=%.2f ms (%.1f FPS) | %.2fx",
        imgsz,
        imgsz,
        runs,
        pt_summary["mean_ms"],
        pt_summary["fps"],
        ort_summary["mean_ms"],
        ort_summary["fps"],
        speedup,
    )
    return {
        "pytorch_cpu": pt_summary,
        "onnx_cpu": ort_summary,
        "speedup": {"factor": speedup},
    }
