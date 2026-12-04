"""Evaluate pretrained vs fine-tuned YOLOv8 on a held-out test split + ONNX benchmark.

Outputs:
    * Console comparison table (pretrained vs fine-tuned, per-class AP, ONNX latency).
    * Figures in ``reports/figures/`` (PR curve, confusion matrix, sample predictions).
    * Structured metrics in ``reports/metrics.json`` under ``"detection"`` and ``"onnx_benchmark"``.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from eval._metrics_io import update_metrics_json
from streamsense.logging_setup import setup_logging
from streamsense.vision.detect import (
    benchmark_onnx_vs_pytorch,
    ensure_vision_cache_env,
    resolve_device,
)

ensure_vision_cache_env()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("eval_detection")


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between ``[N, 4]`` and ``[M, 4]`` xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """101-point COCO interpolated AP."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(mrec, x, side="left")
    vals = [mpre[idx] if idx < len(mpre) else 0.0 for idx in inds]
    return float(np.mean(vals))


def _load_test_split(
    data_yaml: Path,
) -> tuple[list[Path], list[str], dict[Path, list[tuple[str, list[float]]]]]:
    """Load test image paths, class names, and pixel-space xyxy ground truth boxes."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    test_rel = cfg.get("test")
    if not test_rel:
        raise ValueError(f"No 'test' split configured in {data_yaml}")
    img_dir = Path(test_rel) if Path(test_rel).is_absolute() else root / test_rel
    lbl_dir = img_dir.parent / "labels"

    raw_names = cfg["names"]
    names = (
        [raw_names[i] for i in sorted(raw_names)]
        if isinstance(raw_names, dict)
        else list(raw_names)
    )

    images = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    gt_by_img: dict[Path, list[tuple[str, list[float]]]] = {}
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: list[tuple[str, list[float]]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = (float(x) for x in parts[1:])
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                cls_name = names[cid] if 0 <= cid < len(names) else str(cid)
                boxes.append((cls_name, [x1, y1, x2, y2]))
        gt_by_img[img_path] = boxes
    return images, names, gt_by_img


def evaluate_model_on_split(
    weights: str | Path,
    images: list[Path],
    class_names: list[str],
    gt_by_img: dict[Path, list[tuple[str, list[float]]]],
    *,
    imgsz: int = 640,
    conf_thresh: float = 0.001,
    op_conf: float = 0.35,
) -> dict[str, Any]:
    """Run name-aware COCO mAP@0.5, mAP@0.5:0.95, P/R, and confusion matrix evaluation."""
    from ultralytics import YOLO

    device = resolve_device("auto")
    model = YOLO(str(weights), task="detect")

    preds_per_cls: dict[str, list[tuple[Path, float, list[float]]]] = defaultdict(list)
    gt_per_cls_img: dict[str, dict[Path, list[list[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for img_path, gt_list in gt_by_img.items():
        for cls_name, xyxy in gt_list:
            gt_per_cls_img[cls_name][img_path].append(xyxy)

    preds_by_img: dict[Path, list[tuple[str, float, list[float]]]] = defaultdict(list)
    for img_path in images:
        res = model.predict(
            str(img_path),
            conf=conf_thresh,
            iou=0.6,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]
        names_map: dict[int, str] = res.names or {}
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy_arr = res.boxes.xyxy.cpu().numpy()
        conf_arr = res.boxes.conf.cpu().numpy()
        cls_arr = res.boxes.cls.cpu().numpy().astype(int)
        for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
            cname = str(names_map.get(int(cid), str(cid)))
            box_list = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
            preds_per_cls[cname].append((img_path, float(score), box_list))
            if float(score) >= op_conf:
                preds_by_img[img_path].append((cname, float(score), box_list))

    iou_thresholds = np.linspace(0.5, 0.95, 10)
    per_class_ap50: dict[str, float] = {}
    per_class_ap5095: dict[str, float] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for cls_name in class_names:
        gt_map = gt_per_cls_img.get(cls_name, {})
        total_gt = sum(len(v) for v in gt_map.values())
        cls_preds = sorted(preds_per_cls.get(cls_name, []), key=lambda x: x[1], reverse=True)
        if total_gt == 0 or not cls_preds:
            per_class_ap50[cls_name] = 0.0
            per_class_ap5095[cls_name] = 0.0
            pr_curves[cls_name] = (np.array([0.0, 1.0]), np.array([0.0, 0.0]))
            continue

        aps: list[float] = []
        for thr in iou_thresholds:
            matched: dict[Path, np.ndarray] = {
                p: np.zeros(len(boxes), dtype=bool) for p, boxes in gt_map.items()
            }
            tp = np.zeros(len(cls_preds), dtype=np.float64)
            fp = np.zeros(len(cls_preds), dtype=np.float64)
            for idx, (img_p, _score, p_box) in enumerate(cls_preds):
                gt_boxes = gt_map.get(img_p, [])
                if not gt_boxes:
                    fp[idx] = 1.0
                    continue
                ious = _box_iou_matrix(np.asarray([p_box]), np.asarray(gt_boxes))[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thr and not matched[img_p][best_j]:
                    matched[img_p][best_j] = True
                    tp[idx] = 1.0
                else:
                    fp[idx] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / total_gt
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap = _compute_ap(recalls, precisions)
            aps.append(ap)
            if abs(thr - 0.5) < 1e-6:
                per_class_ap50[cls_name] = round(ap, 4)
                pr_curves[cls_name] = (recalls, precisions)
        per_class_ap5095[cls_name] = round(float(np.mean(aps)), 4)

    # Operating-point Precision, Recall, and Confusion Matrix at op_conf & IoU >= 0.5
    n_cls = len(class_names)
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=int)  # last index = background
    tp_op = 0
    fp_op = 0
    fn_op = 0

    for img_path in images:
        gt_items = gt_by_img.get(img_path, [])
        pred_items = sorted(preds_by_img.get(img_path, []), key=lambda x: x[1], reverse=True)
        gt_used = [False] * len(gt_items)

        for p_cls, _p_conf, p_box in pred_items:
            if not gt_items:
                fp_op += 1
                p_i = cls_to_idx.get(p_cls, n_cls)
                cm[p_i, n_cls] += 1
                continue
            gt_arr = np.asarray([b for _, b in gt_items])
            ious = _box_iou_matrix(np.asarray([p_box]), gt_arr)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= 0.5 and not gt_used[best_j]:
                gt_used[best_j] = True
                g_cls = gt_items[best_j][0]
                g_i = cls_to_idx.get(g_cls, n_cls)
                p_i = cls_to_idx.get(p_cls, n_cls)
                cm[p_i, g_i] += 1
                if p_cls == g_cls:
                    tp_op += 1
                else:
                    fp_op += 1
            else:
                fp_op += 1
                p_i = cls_to_idx.get(p_cls, n_cls)
                cm[p_i, n_cls] += 1

        for j, used in enumerate(gt_used):
            if not used:
                fn_op += 1
                g_i = cls_to_idx.get(gt_items[j][0], n_cls)
                cm[n_cls, g_i] += 1

    precision = tp_op / max(1, tp_op + fp_op)
    recall = tp_op / max(1, tp_op + fn_op)

    return {
        "mAP_50": round(float(np.mean(list(per_class_ap50.values()))), 4),
        "mAP_50_95": round(float(np.mean(list(per_class_ap5095.values()))), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap5095,
        "confusion_matrix": cm.tolist(),
        "_pr_curves": pr_curves,
    }


def _save_figures(
    ft_res: dict[str, Any],
    class_names: list[str],
    images: list[Path],
    finetuned_weights: Path,
    figures_dir: Path,
    imgsz: int,
) -> None:
    """Save PR curve, confusion matrix, and sample prediction grid to ``reports/figures/``."""
    from ultralytics import YOLO

    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. PR Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for cls_name in class_names:
        rec, pre = ft_res["_pr_curves"][cls_name]
        ap50 = ft_res["per_class_ap50"][cls_name]
        ax.plot(rec, pre, label=f"{cls_name} (AP@0.5={ap50:.3f})", linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve (mAP@0.5={ft_res['mAP_50']:.3f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "detection_pr_curve.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix
    cm = np.asarray(ft_res["confusion_matrix"], dtype=int)
    labels = [*class_names, "bg"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Ground Truth")
    ax.set_ylabel("Predicted")
    ax.set_title("Detection Confusion Matrix (Test Split)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() * 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figures_dir / "detection_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Sample Predictions Grid (first 4 test images)
    model = YOLO(str(finetuned_weights), task="detect")
    sample_imgs = images[:4]
    tiles: list[np.ndarray] = []
    for img_p in sample_imgs:
        pred = model.predict(str(img_p), conf=0.35, imgsz=imgsz, device="cpu", verbose=False)[0]
        plotted = pred.plot()
        tiles.append(cv2.resize(plotted, (480, 270)))
    if tiles:
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        top = np.hstack(tiles[:2])
        bot = np.hstack(tiles[2:4])
        grid = np.vstack([top, bot])
        cv2.imwrite(str(figures_dir / "detection_sample_predictions.jpg"), grid)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-yaml", type=Path, default=Path("data/processed/yolo_domain/data.yaml"))
    p.add_argument("--pretrained", default="yolov8n.pt")
    p.add_argument("--finetuned", type=Path, default=Path("models/yolo_finetuned.pt"))
    p.add_argument("--onnx", type=Path, default=Path("models/yolo_finetuned.onnx"))
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    args = p.parse_args()
    setup_logging("INFO")

    images, class_names, gt_by_img = _load_test_split(args.data_yaml)
    pre_res = evaluate_model_on_split(
        args.pretrained, images, class_names, gt_by_img, imgsz=args.imgsz
    )
    ft_res = evaluate_model_on_split(
        args.finetuned, images, class_names, gt_by_img, imgsz=args.imgsz
    )

    _save_figures(ft_res, class_names, images, args.finetuned, args.figures_dir, args.imgsz)

    # Copy training curves if present
    train_curve = Path("outputs/yolo_runs/ott_domain/results.png")
    if train_curve.exists():
        shutil.copy2(train_curve, args.figures_dir / "yolo_train_results.png")

    pre_clean = {k: v for k, v in pre_res.items() if not k.startswith("_")}
    ft_clean = {k: v for k, v in ft_res.items() if not k.startswith("_")}

    det_payload = {
        "test_images": len(images),
        "classes": class_names,
        "pretrained": pre_clean,
        "finetuned": ft_clean,
    }
    update_metrics_json("detection", det_payload)

    onnx_bench = None
    if args.onnx.exists():
        onnx_bench = benchmark_onnx_vs_pytorch(
            args.finetuned, args.onnx, imgsz=args.imgsz, warmup=3, runs=20
        )
        update_metrics_json("onnx_benchmark", onnx_bench)

    print("\n=== Detection Before vs After (Held-out Test Split) ===")
    print(f"{'Model':<22} {'mAP@0.5':>9} {'mAP@0.5:0.95':>13} {'Precision':>10} {'Recall':>8}")
    print("-" * 66)
    print(
        f"{'Pretrained (yolov8n)':<22} {pre_clean['mAP_50']:>9.4f} "
        f"{pre_clean['mAP_50_95']:>13.4f} "
        f"{pre_clean['precision']:>10.4f} {pre_clean['recall']:>8.4f}"
    )
    print(
        f"{'Fine-tuned (domain)':<22} {ft_clean['mAP_50']:>9.4f} "
        f"{ft_clean['mAP_50_95']:>13.4f} {ft_clean['precision']:>10.4f} {ft_clean['recall']:>8.4f}"
    )
    print("\nPer-class AP@0.5 (Fine-tuned):")
    for cname, ap in ft_clean["per_class_ap50"].items():
        ap5095 = ft_clean["per_class_ap50_95"][cname]
        print(f"  - {cname:<14}: AP@0.5={ap:.4f}, AP@0.5:0.95={ap5095:.4f}")

    if onnx_bench:
        pt_b = onnx_bench["pytorch_cpu"]
        ort_b = onnx_bench["onnx_cpu"]
        sp_b = onnx_bench["speedup"]
        print("\n=== CPU Inference Latency Benchmark ===")
        print(
            f"PyTorch (.pt) : {pt_b['mean_ms']:.2f} ms "
            f"(p95={pt_b['p95_ms']:.2f} ms, {pt_b['fps']:.1f} FPS)"
        )
        print(
            f"ONNX Runtime  : {ort_b['mean_ms']:.2f} ms "
            f"(p95={ort_b['p95_ms']:.2f} ms, {ort_b['fps']:.1f} FPS) "
            f"[{sp_b['factor']:.2f}x]"
        )


if __name__ == "__main__":
    main()
