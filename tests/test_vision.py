"""Tests for detection, ByteTrack tracking, segmentation, ONNX benchmark, and P2 metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval.eval_detection import _box_iou_matrix, _compute_ap
from eval.eval_tracking import evaluate_tracks

from streamsense.schemas import Detection, SegmentationFrame, TrackPoint
from streamsense.vision.detect import (
    benchmark_onnx_vs_pytorch,
    detect_video,
    detections_to_dataframe,
    load_detections_parquet,
    resolve_device,
    save_detections_parquet,
)
from streamsense.vision.segment import (
    blur_video_masks,
    extract_mask_areas,
    save_segmentation_parquet,
)
from streamsense.vision.track import (
    draw_tracks_video,
    load_tracks_parquet,
    save_tracks_parquet,
    summarize_tracks,
    track_video,
)
from streamsense.vision.train_yolo import load_finetune_config


def test_resolve_device_and_finetune_config() -> None:
    dev = resolve_device("auto")
    assert dev in {"cpu", "cuda:0"}
    assert resolve_device("cpu") == "cpu"
    cfg = load_finetune_config()
    assert cfg["seed"] == 42
    assert cfg["export"]["onnx"] is True


def test_detections_parquet_round_trip(tmp_path: Path) -> None:
    dets = [
        Detection(frame=0, t=0.0, cls_id=0, cls="scoreboard", conf=0.91, xyxy=(10, 20, 110, 70)),
        Detection(
            frame=3, t=0.12, cls_id=1, cls="channel_logo", conf=0.84, xyxy=(500, 10, 580, 50)
        ),
    ]
    df = detections_to_dataframe(dets)
    assert len(df) == 2
    pq = save_detections_parquet(dets, tmp_path / "dets.parquet")
    loaded = load_detections_parquet(pq)
    assert loaded == dets

    empty_pq = save_detections_parquet([], tmp_path / "empty.parquet")
    assert load_detections_parquet(empty_pq) == []


def test_tracks_parquet_summary_and_eval_metrics(tmp_path: Path) -> None:
    points = [
        TrackPoint(
            frame=0,
            t=0.0,
            track_id=1,
            cls_id=0,
            cls="scoreboard",
            conf=0.9,
            xyxy=(10.0, 10.0, 110.0, 60.0),
            speed_px_s=0.0,
        ),
        TrackPoint(
            frame=1,
            t=0.5,
            track_id=1,
            cls_id=0,
            cls="scoreboard",
            conf=0.92,
            xyxy=(30.0, 10.0, 130.0, 60.0),
            speed_px_s=40.0,
        ),
        TrackPoint(
            frame=2,
            t=1.0,
            track_id=2,  # simulated ID switch on frame 2
            cls_id=0,
            cls="scoreboard",
            conf=0.88,
            xyxy=(50.0, 10.0, 150.0, 60.0),
            speed_px_s=0.0,
        ),
    ]
    pq = save_tracks_parquet(points, tmp_path / "tracks.parquet")
    assert load_tracks_parquet(pq) == points

    summaries = summarize_tracks(points, frame_width=640, frame_height=360)
    assert len(summaries) == 2
    assert summaries[0].dwell_s == pytest.approx(0.5)
    assert summaries[0].mean_speed_px_s == pytest.approx(20.0)

    gt = [
        {"frame": 0, "gt_id": 10, "xyxy": [10.0, 10.0, 110.0, 60.0]},
        {"frame": 1, "gt_id": 10, "xyxy": [30.0, 10.0, 130.0, 60.0]},
        {"frame": 2, "gt_id": 10, "xyxy": [50.0, 10.0, 150.0, 60.0]},
    ]
    metrics = evaluate_tracks(gt, points)
    assert metrics["id_switches"] == 1
    assert metrics["tp"] == 3
    assert 0.0 < metrics["idf1"] < 1.0


def test_detection_eval_iou_and_ap() -> None:
    import numpy as np

    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    iou = _box_iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(0.0)
    ap = _compute_ap(np.array([0.5, 1.0]), np.array([1.0, 1.0]))
    assert ap == pytest.approx(1.0)


def test_segmentation_parquet_round_trip(tmp_path: Path) -> None:
    import pandas as pd

    frames = [
        SegmentationFrame(
            frame=0, t=0.0, subject_area_ratio=0.125, person_area_ratio=0.1, num_instances=1
        )
    ]
    pq = save_segmentation_parquet(frames, tmp_path / "seg.parquet")
    df = pd.read_parquet(pq)
    assert len(df) == 1
    assert df.loc[0, "person_area_ratio"] == pytest.approx(0.1)


@pytest.mark.needs_ffmpeg
def test_draw_tracks_video_renders_mp4(synthetic_video: Path, tmp_path: Path) -> None:
    pts = [
        TrackPoint(
            frame=0, t=0.0, track_id=1, cls_id=0, cls="box", conf=0.9, xyxy=(20, 20, 100, 80)
        ),
        TrackPoint(
            frame=1, t=0.04, track_id=1, cls_id=0, cls="box", conf=0.9, xyxy=(30, 25, 110, 85)
        ),
    ]
    out_mp4 = draw_tracks_video(synthetic_video, pts, tmp_path / "overlay.mp4")
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0


@pytest.mark.needs_ffmpeg
def test_yolo_detect_track_segment_and_onnx_if_weights_present(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    ft_pt = Path("models/yolo_finetuned.pt")
    ft_onnx = Path("models/yolo_finetuned.onnx")
    seg_pt = Path("yolov8n-seg.pt")
    if not (ft_pt.exists() and ft_onnx.exists() and seg_pt.exists()):
        pytest.skip("Local YOLO weights not present in workspace")

    from streamsense.io.ffmpeg_ops import cut

    short_clip = cut(synthetic_video, tmp_path / "short_1s.mp4", 0.0, 0.8, accurate=True)

    dets = detect_video(short_clip, weights=ft_pt, frame_stride=5, imgsz=320, device="cpu")
    assert isinstance(dets, list)

    tracking_clip = Path("data/interim/tracking_eval.mp4")
    if tracking_clip.exists():
        short_track = cut(tracking_clip, tmp_path / "track_1s.mp4", 0.0, 0.8, accurate=True)
        pts = track_video(short_track, weights=ft_pt, imgsz=320, frame_stride=3, device="cpu")
        assert len(pts) > 0

    seg_frames = extract_mask_areas(
        short_clip, weights=seg_pt, frame_stride=10, imgsz=320, device="cpu"
    )
    assert len(seg_frames) >= 1

    blurred = blur_video_masks(
        short_clip,
        tmp_path / "privacy_blur.mp4",
        mode="privacy",
        weights=seg_pt,
        imgsz=320,
        device="cpu",
    )
    assert blurred.exists() and blurred.stat().st_size > 0

    bench = benchmark_onnx_vs_pytorch(ft_pt, ft_onnx, imgsz=320, warmup=1, runs=3)
    assert bench["onnx_cpu"]["mean_ms"] > 0
    assert bench["pytorch_cpu"]["mean_ms"] > 0
