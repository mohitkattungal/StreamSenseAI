"""Evaluate ByteTrack multi-object tracking (ID switches, fragmentation, IDF1)."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval._metrics_io import update_metrics_json
from streamsense.logging_setup import setup_logging
from streamsense.schemas import TrackPoint
from streamsense.vision.track import draw_tracks_video, save_tracks_parquet, track_video

log = logging.getLogger("eval_tracking")


def _iou(
    box_a: list[float] | tuple[float, float, float, float], box_b: tuple[float, float, float, float]
) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_tracks(
    gt_records: list[dict[str, Any]],
    pred_points: list[TrackPoint],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute ID switches, fragmentation, MOTA-approx, and global Hungarian IDF1."""
    gt_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in gt_records:
        gt_by_frame[int(rec["frame"])].append(rec)

    pred_by_frame: dict[int, list[TrackPoint]] = defaultdict(list)
    for pt in pred_points:
        pred_by_frame[pt.frame].append(pt)

    gt_ids = sorted({int(r["gt_id"]) for r in gt_records})
    pred_ids = sorted({p.track_id for p in pred_points})
    gt_idx = {gid: i for i, gid in enumerate(gt_ids)}
    pred_idx = {pid: j for j, pid in enumerate(pred_ids)}

    # Overlap counts between (gt_id, pred_id) across frames for global IDF1
    overlap = np.zeros((len(gt_ids), len(pred_ids)), dtype=int)
    last_matched_pred: dict[int, int] = {}
    was_tracked_prev: dict[int, bool] = defaultdict(bool)
    id_switches = 0
    fragmentations = 0
    tp = 0
    fp = 0
    fn = 0

    all_frames = sorted(set(gt_by_frame) | set(pred_by_frame))
    for frame in all_frames:
        gts = gt_by_frame.get(frame, [])
        preds = pred_by_frame.get(frame, [])
        matched_gt: dict[int, int] = {}

        if gts and preds:
            cost = np.ones((len(gts), len(preds)), dtype=np.float64)
            for i, g in enumerate(gts):
                for j, p in enumerate(preds):
                    val = _iou(g["xyxy"], p.xyxy)
                    cost[i, j] = 1.0 - val
            row_ind, col_ind = linear_sum_assignment(cost)
            matched_pred_indices: set[int] = set()
            for r, c in zip(row_ind, col_ind, strict=True):
                iou_val = 1.0 - cost[r, c]
                if iou_val >= iou_threshold:
                    gid = int(gts[r]["gt_id"])
                    pid = preds[c].track_id
                    matched_gt[gid] = pid
                    matched_pred_indices.add(c)
                    overlap[gt_idx[gid], pred_idx[pid]] += 1
                    tp += 1
            fp += len(preds) - len(matched_pred_indices)
            fn += len(gts) - len(matched_gt)
        else:
            fp += len(preds)
            fn += len(gts)

        for g in gts:
            gid = int(g["gt_id"])
            if gid in matched_gt:
                pid = matched_gt[gid]
                if gid in last_matched_pred and last_matched_pred[gid] != pid:
                    id_switches += 1
                if gid in last_matched_pred and not was_tracked_prev[gid]:
                    fragmentations += 1
                last_matched_pred[gid] = pid
                was_tracked_prev[gid] = True
            else:
                was_tracked_prev[gid] = False

    # Global optimal assignment for IDF1
    idtp = 0
    if overlap.size > 0:
        r_ind, c_ind = linear_sum_assignment(-overlap)
        idtp = int(sum(overlap[r, c] for r, c in zip(r_ind, c_ind, strict=True)))
    total_gt_obs = len(gt_records)
    total_pred_obs = len(pred_points)
    idf1 = (2.0 * idtp) / max(1, total_gt_obs + total_pred_obs)
    mota = 1.0 - (fn + fp + id_switches) / max(1, total_gt_obs)

    return {
        "total_gt_boxes": total_gt_obs,
        "total_pred_boxes": total_pred_obs,
        "unique_gt_ids": len(gt_ids),
        "unique_pred_ids": len(pred_ids),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "idf1": round(idf1, 4),
        "mota": round(mota, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt-json", type=Path, default=Path("eval/labels/tracking_eval_gt.json"))
    p.add_argument("--weights", type=Path, default=Path("models/yolo_finetuned.pt"))
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out-video", type=Path, default=Path("outputs/p2_demo/tracking_overlay.mp4"))
    p.add_argument("--out-parquet", type=Path, default=Path("outputs/p2_demo/tracks.parquet"))
    args = p.parse_args()
    setup_logging("INFO")

    gt_payload = json.loads(args.gt_json.read_text(encoding="utf-8"))
    video_path = Path(gt_payload["video"])
    pred_points = track_video(
        video_path,
        weights=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
    )
    save_tracks_parquet(pred_points, args.out_parquet)
    draw_tracks_video(video_path, pred_points, args.out_video)

    metrics = evaluate_tracks(gt_payload["tracks"], pred_points)
    update_metrics_json("tracking", metrics)

    print("\n=== ByteTrack Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k:<20}: {v}")


if __name__ == "__main__":
    main()
