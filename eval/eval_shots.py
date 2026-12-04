"""Shot-boundary detector evaluation (content vs adaptive vs histogram).

Generates a deterministic 12.0 s video with hard cuts and a gradual fade transition
plus within-shot pan motion, evaluates boundary F1 within a tolerance window, and
records metrics into ``reports/metrics.json`` under ``"shots"``.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from eval._metrics_io import DEFAULT_METRICS_PATH, update_metrics_json
from streamsense.logging_setup import setup_logging
from streamsense.video.shots import DetectorKind, detect_shots

log = logging.getLogger("eval_shots")


def match_cut_boundaries(
    gt_cuts_s: Sequence[float],
    pred_cuts_s: Sequence[float],
    *,
    tolerance_s: float = 0.25,
) -> dict[str, float]:
    """One-to-one greedy matching of predicted cut times against ground-truth cuts."""
    matched_errors: list[float] = []
    used_pred: set[int] = set()

    for gt in sorted(gt_cuts_s):
        best_idx: int | None = None
        best_err = tolerance_s + 1e-9
        for p_idx, pred in enumerate(pred_cuts_s):
            if p_idx in used_pred:
                continue
            err = abs(pred - gt)
            if err <= tolerance_s and err < best_err:
                best_err = err
                best_idx = p_idx
        if best_idx is not None:
            used_pred.add(best_idx)
            matched_errors.append(best_err)

    tp = len(matched_errors)
    fp = max(0, len(pred_cuts_s) - tp)
    fn = max(0, len(gt_cuts_s) - tp)
    prec = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mean_err_ms = float(np.mean(matched_errors) * 1000.0) if matched_errors else 0.0

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_error_ms": round(mean_err_ms, 2),
    }


def _synthesize_shot_benchmark(out_path: Path, fps: int = 25) -> tuple[Path, list[float]]:
    """Create a 12.0 s video with 5 known cut boundaries (4 hard cuts + 1 fast fade)."""
    w, h = 480, 270
    dur_s = 12.0
    total_frames = int(dur_s * fps)
    gt_cuts_s = [2.0, 4.0, 6.0, 8.0, 10.0]

    palettes = [
        (30, 80, 180),
        (190, 50, 50),
        (45, 165, 65),
        (180, 160, 40),
        (140, 40, 175),
        (210, 110, 40),
    ]

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
        float(fps),
        (w, h),
    )
    try:
        for f in range(total_frames):
            t = f / fps
            shot_idx = min(5, int(t // 2.0))
            base = np.zeros((h, w, 3), dtype=np.uint8)
            base[:, :] = palettes[shot_idx]

            # Add deterministic visual texture + within-shot pan motion to test FP resilience.
            offset_x = (f * 4) % w
            cv2.rectangle(base, (offset_x, 40), (offset_x + 70, 210), (245, 245, 245), -1)
            cv2.circle(base, ((w - offset_x) % w, 135), 35, (20, 20, 20), -1)

            # Soft 3-frame transition across the 8.0 s boundary
            if 7.92 <= t < 8.08:
                alpha = (t - 7.92) / 0.16
                prev_bg = np.full((h, w, 3), palettes[3], dtype=np.uint8)
                next_bg = np.full((h, w, 3), palettes[4], dtype=np.uint8)
                base = cv2.addWeighted(prev_bg, 1.0 - alpha, next_bg, alpha, 0.0)

            writer.write(base)
    finally:
        writer.release()

    return out_path, gt_cuts_s


def evaluate_shots(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Compare ``content``, ``adaptive``, and ``histogram`` shot detectors."""
    detectors: tuple[DetectorKind, ...] = ("content", "adaptive", "histogram")
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        vid_path, gt_cuts = _synthesize_shot_benchmark(Path(tmp) / "shot_bench.mp4")
        for det in detectors:
            t0 = perf_counter()
            shots = detect_shots(vid_path, detector=det, min_shot_len_s=0.8)
            elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
            pred_cuts = [s.end_s for s in shots[:-1]]
            metrics = match_cut_boundaries(gt_cuts, pred_cuts, tolerance_s=0.3)
            metrics["predicted_shots"] = float(len(shots))
            metrics["runtime_ms"] = elapsed_ms
            results[det] = metrics

    payload: dict[str, Any] = {
        "benchmark": "synthetic_12s_6shots_pan_plus_dissolve",
        "num_gt_cuts": 5,
        "tolerance_s": 0.3,
        "detectors": results,
    }
    update_metrics_json("shots", payload, path=metrics_path)
    return payload


def main() -> None:
    setup_logging("INFO")
    payload = evaluate_shots()
    print("\n=== Shot Boundary Evaluation (5 GT cuts, 12 s) ===")
    print(
        f"{'Detector':<12} {'Shots':>6} {'Prec':>7} {'Rec':>7} "
        f"{'F1':>7} {'Err(ms)':>9} {'Time(ms)':>9}"
    )
    print("-" * 62)
    for det, m in payload["detectors"].items():
        print(
            f"{det:<12} {int(m['predicted_shots']):>6d} {m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} {m['f1']:>7.4f} "
            f"{m['mean_error_ms']:>9.2f} {m['runtime_ms']:>9.2f}"
        )


if __name__ == "__main__":
    main()
