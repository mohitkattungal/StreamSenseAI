"""YAML-driven YOLOv8n fine-tuning, ONNX export, and CPU latency benchmarking.

Why this design:
    * Training hyperparameters, augmentation probabilities, early-stopping patience,
      and seed are stored in ``configs/yolo_finetune.yaml`` so every run is
      reproducible and diffable.
    * Exporting best weights to ONNX (``opset=12``) lets CPU deployments run via
      ``onnxruntime`` without carrying full PyTorch overhead.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Any

import yaml

from streamsense.logging_setup import setup_logging
from streamsense.vision.detect import (
    benchmark_onnx_vs_pytorch,
    ensure_vision_cache_env,
    resolve_device,
)

log = logging.getLogger(__name__)


def load_finetune_config(path: str | Path = "configs/yolo_finetune.yaml") -> dict[str, Any]:
    """Load the YOLO fine-tuning YAML configuration."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Finetune config not found: {cfg_path}")
    data: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return data


def train_yolo_domain(
    config_path: str | Path = "configs/yolo_finetune.yaml",
    *,
    epochs_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | None = None,
    out_weights: str | Path = "models/yolo_finetuned.pt",
    figures_dir: str | Path = "reports/figures",
    runs_dir: str | Path = "outputs/yolo_runs",
    run_name: str = "ott_domain",
) -> dict[str, Any]:
    """Fine-tune YOLOv8 on the configured domain dataset and export best + ONNX weights."""
    ensure_vision_cache_env()
    try:
        import onnx as _onnx  # noqa: F401  # import before torch to avoid Windows DLL load order conflict
    except ImportError:
        pass
    from ultralytics import YOLO

    cfg = load_finetune_config(config_path)
    data_yaml = Path(cfg["data_yaml"])
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}. Run 'python scripts/download_data.py' first."
        )

    base_weights = str(cfg.get("base_weights", "yolov8n.pt"))
    epochs = epochs_override if epochs_override is not None else int(cfg.get("epochs", 50))
    patience = int(cfg.get("patience", 10))
    imgsz = imgsz_override if imgsz_override is not None else int(cfg.get("imgsz", 640))
    batch = batch_override if batch_override is not None else int(cfg.get("batch", 16))
    seed = int(cfg.get("seed", 42))
    device = resolve_device(str(cfg.get("device", "auto")))
    augment: dict[str, Any] = cfg.get("augment", {})
    export_cfg: dict[str, Any] = cfg.get("export", {})

    model = YOLO(base_weights)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "patience": patience,
        "imgsz": imgsz,
        "batch": batch,
        "seed": seed,
        "deterministic": True,
        "device": device,
        "project": str(Path(runs_dir).resolve()),
        "name": run_name,
        "exist_ok": True,
        "plots": True,
        "verbose": False,
        "workers": 0 if device == "cpu" else 4,
        **augment,
    }

    log.info(
        "Starting YOLOv8 fine-tuning: base=%s data=%s epochs=%d imgsz=%d batch=%d dev=%s seed=%d",
        base_weights,
        data_yaml,
        epochs,
        imgsz,
        batch,
        device,
        seed,
    )
    results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Training completed but no checkpoint found in {save_dir / 'weights'}")

    dst_pt = Path(out_weights)
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, dst_pt)
    log.info("Saved best fine-tuned weights -> %s", dst_pt)

    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for plot_name in ("results.png", "results.csv"):
        src_plot = save_dir / plot_name
        if src_plot.exists():
            shutil.copy2(src_plot, fig_dir / f"yolo_train_{plot_name}")

    onnx_path: Path | None = None
    bench: dict[str, Any] | None = None
    if export_cfg.get("onnx", True):
        best_model = YOLO(str(dst_pt))
        opset = int(export_cfg.get("opset", 12))
        exported = Path(best_model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=False))
        onnx_path = dst_pt.with_suffix(".onnx")
        if exported.resolve() != onnx_path.resolve():
            shutil.move(str(exported), str(onnx_path))
        log.info("Exported ONNX weights -> %s", onnx_path)
        bench = benchmark_onnx_vs_pytorch(dst_pt, onnx_path, imgsz=imgsz, warmup=2, runs=15)

    return {
        "best_weights": str(dst_pt),
        "onnx_weights": str(onnx_path) if onnx_path else None,
        "train_run_dir": str(save_dir),
        "onnx_benchmark": bench,
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on domain dataset.")
    parser.add_argument("--config", default="configs/yolo_finetune.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--out", default="models/yolo_finetuned.pt")
    args = parser.parse_args(argv)
    setup_logging("INFO")
    train_yolo_domain(
        args.config,
        epochs_override=args.epochs,
        imgsz_override=args.imgsz,
        batch_override=args.batch,
        out_weights=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
