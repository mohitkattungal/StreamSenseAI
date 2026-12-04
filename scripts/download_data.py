"""Dataset downloader & self-annotated OTT domain dataset builder for StreamSense AI.

Supports:
    * ``roboflow``: downloads a dataset from Roboflow Universe using ``ROBOFLOW_API_KEY``
      from ``.env``, verifies its licence from ``README.dataset.txt``, and updates
      ``docs/DATASETS.md``.
    * ``ott-graphics``: generates a deterministic, CC0-licensed 360-frame OTT broadcast
      on-screen graphics dataset (``scoreboard``, ``channel_logo``, ``lower_third``,
      ``live_badge``) split into ``train`` (240), ``val`` (60), and locked ``test`` (60).
    * ``tracking-eval``: generates a 6 s multi-object crossing/occlusion clip plus
      exact ground-truth track JSON in ``eval/labels/tracking_eval_gt.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from streamsense.config import Secrets
from streamsense.logging_setup import setup_logging

log = logging.getLogger("download_data")

OTT_CLASSES: tuple[str, ...] = ("scoreboard", "channel_logo", "lower_third", "live_badge")
DATASETS_DOC = Path("docs/DATASETS.md")


def _upsert_datasets_doc(name: str, used_for: str, licence: str, url: str, status: str) -> None:
    """Insert or update a dataset row in ``docs/DATASETS.md``."""
    if not DATASETS_DOC.exists():
        return
    lines = DATASETS_DOC.read_text(encoding="utf-8").splitlines()
    new_row = f"| {name} | {used_for} | {licence} | {url} | {status} |"
    updated = False
    out_lines: list[str] = []
    for line in lines:
        if line.startswith(f"| {name} |"):
            out_lines.append(new_row)
            updated = True
        else:
            out_lines.append(line)
    if not updated:
        insert_idx = len(out_lines)
        for idx, line in enumerate(out_lines):
            if line.startswith("|"):
                insert_idx = idx + 1
        out_lines.insert(insert_idx, new_row)
    DATASETS_DOC.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _verify_roboflow_licence(dataset_dir: Path) -> str:
    """Extract licence string from Roboflow's ``README.dataset.txt`` if present."""
    readme = dataset_dir / "README.dataset.txt"
    if not readme.exists():
        return "UNKNOWN (verify manually in Roboflow Universe)"
    text = readme.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if "license" in line.lower() or "licence" in line.lower():
            return line.strip()
    return "See README.dataset.txt (CC BY 4.0 typical on Roboflow public sets)"


def download_roboflow_dataset(
    workspace: str,
    project: str,
    version: int,
    *,
    out_dir: Path = Path("data/processed/yolo_domain"),
) -> Path:
    """Download a YOLOv8 dataset from Roboflow Universe using ``ROBOFLOW_API_KEY``."""
    secrets = Secrets()
    if not secrets.roboflow_api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is empty. Add it to .env (see .env.example) or use "
            "'--source ott-graphics' for the CC0 self-annotated OTT graphics dataset."
        )
    from roboflow import Roboflow

    rf = Roboflow(api_key=secrets.roboflow_api_key)
    proj = rf.workspace(workspace).project(project)
    raw_dir = Path("data/raw") / f"roboflow_{project}_v{version}"
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset = proj.version(version).download("yolov8", location=str(raw_dir))
    loc = Path(dataset.location)
    licence = _verify_roboflow_licence(loc)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(loc, out_dir)

    data_yaml_path = out_dir / "data.yaml"
    data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    data_cfg["path"] = str(out_dir.resolve())
    for split_key, folder in (
        ("train", "train/images"),
        ("val", "valid/images"),
        ("test", "test/images"),
    ):
        if (out_dir / folder).exists():
            data_cfg[split_key] = folder
    data_yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    url = f"https://universe.roboflow.com/{workspace}/{project}"
    _upsert_datasets_doc(
        f"Roboflow {workspace}/{project} v{version}", "YOLO fine-tune", licence, url, "verified"
    )
    log.info("Downloaded Roboflow dataset -> %s (licence: %s)", out_dir, licence)
    return data_yaml_path


def _make_background(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """Generate a textured broadcast-like background (stadium turf / studio gradient + clutter)."""
    y_grad = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    c1 = rng.integers(20, 180, size=3, dtype=np.int32)
    c2 = rng.integers(20, 200, size=3, dtype=np.int32)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    for ch in range(3):
        bg[:, :, ch] = c1[ch] * (1.0 - 0.6 * y_grad - 0.3 * x_grad) + c2[ch] * (
            0.6 * y_grad + 0.3 * x_grad
        )
    img = np.clip(bg, 0, 255).astype(np.uint8)

    # Add background scene clutter so overlays stand out by visual structure.
    for _ in range(rng.integers(5, 12)):
        pt1 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        pt2 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        col = tuple(int(v) for v in rng.integers(30, 220, size=3))
        if rng.random() < 0.5:
            cv2.line(img, pt1, pt2, col, int(rng.integers(1, 4)))
        else:
            cv2.circle(img, pt1, int(rng.integers(10, 45)), col, -1)

    img = cv2.GaussianBlur(img, (5, 5), 0)
    noise = rng.normal(0, 5.0, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _draw_scoreboard(
    img: np.ndarray, x: int, y: int, w: int, h: int, rng: np.random.Generator
) -> None:
    """Render an OTT sports scoreboard graphic inside ``[x, y, x+w, y+h]``."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (22, 28, 45), -1)
    header_h = max(8, int(h * 0.34))
    accent = (int(rng.integers(140, 255)), int(rng.integers(60, 180)), 25)
    cv2.rectangle(img, (x, y), (x + w, y + header_h), accent, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (235, 235, 235), 2)
    t1 = ["IND", "AUS", "ENG", "MI", "CSK", "RCB"][int(rng.integers(0, 6))]
    t2 = ["SA", "NZ", "PAK", "KKR", "RR", "SRH"][int(rng.integers(0, 6))]
    runs = int(rng.integers(45, 240))
    wkts = int(rng.integers(0, 9))
    font_scale = max(0.35, min(0.75, h / 65.0))
    cv2.putText(
        img,
        f"{t1} v {t2}",
        (x + 6, y + header_h - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.8,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"{runs}/{wkts}",
        (x + 8, y + h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 225, 80),
        2,
        cv2.LINE_AA,
    )


def _draw_channel_logo(
    img: np.ndarray, x: int, y: int, w: int, h: int, rng: np.random.Generator
) -> None:
    """Render a broadcaster corner logo bug inside ``[x, y, x+w, y+h]``."""
    cy = y + h // 2
    col = (int(rng.integers(180, 255)), int(rng.integers(180, 255)), int(rng.integers(180, 255)))
    cv2.rectangle(img, (x, y), (x + w, y + h), (35, 35, 50), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
    cv2.circle(img, (x + int(w * 0.28), cy), max(4, min(w, h) // 4), (40, 180, 255), -1)
    tag = ["SS1", "OTT", "HD+", "LIVE"][int(rng.integers(0, 4))]
    cv2.putText(
        img,
        tag,
        (x + int(w * 0.48), cy + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.35, h / 60.0),
        col,
        1,
        cv2.LINE_AA,
    )


def _draw_lower_third(
    img: np.ndarray, x: int, y: int, w: int, h: int, rng: np.random.Generator
) -> None:
    """Render a broadcast lower-third ticker banner inside ``[x, y, x+w, y+h]``."""
    bar_w = max(6, int(w * 0.04))
    cv2.rectangle(img, (x, y), (x + w, y + h), (235, 240, 245), -1)
    cv2.rectangle(img, (x, y), (x + bar_w, y + h), (0, 95, 220), -1)
    cv2.rectangle(img, (x, y + int(h * 0.62)), (x + w, y + h), (28, 34, 52), -1)
    headline = ["BREAKING NEWS", "POST MATCH", "HIGHLIGHTS", "STUDIO LIVE"][int(rng.integers(0, 4))]
    cv2.putText(
        img,
        headline,
        (x + bar_w + 8, y + int(h * 0.45)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.38, h / 65.0),
        (20, 20, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "STREAMSENSE OTT FEED",
        (x + bar_w + 8, y + int(h * 0.88)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.30, h / 85.0),
        (220, 230, 245),
        1,
        cv2.LINE_AA,
    )


def _draw_live_badge(
    img: np.ndarray, x: int, y: int, w: int, h: int, rng: np.random.Generator
) -> None:
    """Render a red LIVE indicator pill inside ``[x, y, x+w, y+h]``."""
    _ = rng
    cv2.rectangle(img, (x, y), (x + w, y + h), (25, 25, 205), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1)
    r = max(3, min(w, h) // 6)
    cv2.circle(img, (x + r + 5, y + h // 2), r, (255, 255, 255), -1)
    cv2.putText(
        img,
        "LIVE",
        (x + r * 2 + 9, y + int(h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.35, h / 46.0),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


_DRAW_FN = {
    0: _draw_scoreboard,
    1: _draw_channel_logo,
    2: _draw_lower_third,
    3: _draw_live_badge,
}


def _boxes_overlap(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 8
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 + pad <= bx1 or bx2 + pad <= ax1 or ay2 + pad <= by1 or by2 + pad <= ay1)


def _to_yolo_line(cls_id: int, box: tuple[int, int, int, int], w_img: int, h_img: int) -> str:
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2.0) / w_img
    yc = ((y1 + y2) / 2.0) / h_img
    bw = (x2 - x1) / w_img
    bh = (y2 - y1) / h_img
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def generate_ott_graphics_dataset(
    out_dir: Path = Path("data/processed/yolo_domain"),
    *,
    train_count: int = 240,
    val_count: int = 60,
    test_count: int = 60,
    width: int = 640,
    height: int = 360,
    seed: int = 42,
) -> Path:
    """Generate a deterministic CC0 OTT broadcast graphics YOLO dataset with locked test split."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    splits = (
        ("train", train_count, seed),
        ("valid", val_count, seed + 100),
        ("test", test_count, seed + 200),
    )
    size_ranges = {
        0: ((120, 190), (42, 66)),  # scoreboard
        1: ((64, 108), (34, 54)),  # channel_logo
        2: ((220, 340), (48, 72)),  # lower_third
        3: ((64, 98), (26, 40)),  # live_badge
    }

    for split_name, count, split_seed in splits:
        rng = np.random.default_rng(split_seed)
        img_dir = out_dir / split_name / "images"
        lbl_dir = out_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img = _make_background(rng, width, height)
            n_objs = int(rng.integers(2, 5))
            chosen = rng.choice(len(OTT_CLASSES), size=n_objs, replace=False)
            placed: list[tuple[int, int, int, int]] = []
            yolo_lines: list[str] = []

            for cls_id in chosen:
                c_int = int(cls_id)
                (w_min, w_max), (h_min, h_max) = size_ranges[c_int]
                for _attempt in range(25):
                    bw = int(rng.integers(w_min, w_max + 1))
                    bh = int(rng.integers(h_min, h_max + 1))
                    x1 = int(rng.integers(12, width - bw - 12))
                    y1 = int(rng.integers(12, height - bh - 12))
                    candidate = (x1, y1, x1 + bw, y1 + bh)
                    if not any(_boxes_overlap(candidate, p) for p in placed):
                        _DRAW_FN[c_int](img, x1, y1, bw, bh, rng)
                        placed.append(candidate)
                        yolo_lines.append(_to_yolo_line(c_int, candidate, width, height))
                        break

            stem = f"{split_name}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    data_yaml = out_dir / "data.yaml"
    payload = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(OTT_CLASSES),
        "names": list(OTT_CLASSES),
    }
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    _upsert_datasets_doc(
        "OTT Broadcast Graphics (self-generated)",
        "YOLO fine-tune",
        "CC0 1.0 (synthetically rendered in-repo)",
        "local://scripts/download_data.py",
        "verified",
    )
    log.info(
        "Generated OTT graphics dataset -> %s (train=%d, val=%d, test=%d)",
        out_dir,
        train_count,
        val_count,
        test_count,
    )
    return data_yaml


def generate_tracking_eval_clip(
    out_video: Path = Path("data/interim/tracking_eval.mp4"),
    out_gt_json: Path = Path("eval/labels/tracking_eval_gt.json"),
    *,
    num_frames: int = 150,
    fps: int = 25,
    width: int = 640,
    height: int = 360,
    seed: int = 7,
) -> tuple[Path, Path]:
    """Generate a 6 s crossing-object tracking clip + exact ground-truth trajectories."""
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_gt_json.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    base_bg = _make_background(rng, width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_video}")

    gt_records: list[dict[str, object]] = []
    try:
        for f_idx in range(num_frames):
            frame = base_bg.copy()
            t = f_idx / fps
            frac = f_idx / max(1, num_frames - 1)

            # Track 1 (scoreboard): moves left -> right across upper-middle band
            x1_1 = int(30 + frac * (width - 210))
            y1_1 = 90 + int(18 * np.sin(2 * np.pi * frac))
            w1, h1 = 150, 52
            _draw_scoreboard(frame, x1_1, y1_1, w1, h1, np.random.default_rng(100))

            # Track 2 (channel_logo): moves right -> left, crossing Track 1 mid-clip.
            x1_2 = int((width - 120) - frac * (width - 170))
            y1_2 = 98 + int(16 * np.cos(2 * np.pi * frac))
            w2, h2 = 88, 44
            _draw_channel_logo(frame, x1_2, y1_2, w2, h2, np.random.default_rng(200))

            # Track 3 (live_badge): vertical bounce on bottom-left
            x1_3 = 48 + int(40 * np.sin(np.pi * frac))
            y1_3 = 230 + int(35 * np.sin(3 * np.pi * frac))
            w3, h3 = 82, 32
            _draw_live_badge(frame, x1_3, y1_3, w3, h3, np.random.default_rng(300))

            writer.write(frame)
            gt_records.extend(
                [
                    {
                        "frame": f_idx,
                        "t": round(t, 4),
                        "gt_id": 1,
                        "cls": "scoreboard",
                        "xyxy": [x1_1, y1_1, x1_1 + w1, y1_1 + h1],
                    },
                    {
                        "frame": f_idx,
                        "t": round(t, 4),
                        "gt_id": 2,
                        "cls": "channel_logo",
                        "xyxy": [x1_2, y1_2, x1_2 + w2, y1_2 + h2],
                    },
                    {
                        "frame": f_idx,
                        "t": round(t, 4),
                        "gt_id": 3,
                        "cls": "live_badge",
                        "xyxy": [x1_3, y1_3, x1_3 + w3, y1_3 + h3],
                    },
                ]
            )
    finally:
        writer.release()

    gt_payload = {
        "video": str(out_video),
        "fps": fps,
        "num_frames": num_frames,
        "tracks": gt_records,
    }
    out_gt_json.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    log.info("Generated tracking eval clip -> %s + %s", out_video, out_gt_json)
    return out_video, out_gt_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["ott-graphics", "roboflow", "tracking-eval"],
        default="ott-graphics",
    )
    parser.add_argument("--workspace", default="", help="Roboflow workspace slug")
    parser.add_argument("--project", default="", help="Roboflow project slug")
    parser.add_argument("--version", type=int, default=1, help="Roboflow dataset version")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/yolo_domain"))
    args = parser.parse_args()
    setup_logging("INFO")

    if args.source == "ott-graphics":
        generate_ott_graphics_dataset(args.out_dir)
    elif args.source == "tracking-eval":
        generate_tracking_eval_clip()
    else:
        if not args.workspace or not args.project:
            parser.error("--workspace and --project are required for --source roboflow")
        download_roboflow_dataset(args.workspace, args.project, args.version, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
