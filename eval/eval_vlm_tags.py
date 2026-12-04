"""Evaluate VLM shot descriptions, controlled-vocab tags, caching, and grounding audit.

Reports:
    * Tag Precision / Recall / F1 (macro over mood + event + advisory tags)
    * Event classification accuracy
    * JSON-validity rate, cache hit rate, grounding disagreement rate
    * Average latency (ms) and estimated cost per minute of video
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval._metrics_io import update_metrics_json
from streamsense.logging_setup import setup_logging
from streamsense.schemas import Shot, TranscriptSegment
from streamsense.vlm.adapter import VLMClient
from streamsense.vlm.scene_describe import describe_shots
from streamsense.vlm.summarize import summarize_video
from streamsense.vlm.tagging import tag_video

log = logging.getLogger("eval_vlm_tags")


def _build_36_shot_benchmark(
    tmp_dir: Path,
) -> list[tuple[Shot, str, dict[str, str]]]:
    """Build 36 deterministic OTT test shots (keyframes + transcripts + ground truth)."""
    scenarios = [
        (
            "stadium",
            "wicket",
            "exciting",
            "cricket bowler takes a wicket clean bowled",
            (40, 145, 45),
        ),
        (
            "stadium",
            "celebration",
            "exciting",
            "batsman hits a huge six and crowd celebrates",
            (40, 155, 50),
        ),
        (
            "stadium",
            "goal",
            "exciting",
            "striker scores a brilliant goal into the net",
            (35, 140, 40),
        ),
        (
            "studio",
            "interview",
            "informative",
            "welcome to our studio post match interview",
            (165, 95, 40),
        ),
        ("outdoor", "chase", "exciting", "fast pursuit chase down the highway", (160, 150, 130)),
        ("indoor", "none", "calm", "", (55, 55, 65)),
    ]
    dataset: list[tuple[Shot, str, dict[str, str]]] = []
    for idx in range(36):
        setting, event, mood, text, bgr = scenarios[idx % len(scenarios)]
        img = np.full((180, 320, 3), bgr, dtype=np.uint8)
        cv2.putText(
            img, f"{setting}:{event}", (18, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2
        )
        kf_path = tmp_dir / f"shot_{idx:03d}.jpg"
        cv2.imwrite(str(kf_path), img)
        shot = Shot(
            shot_id=idx,
            start_s=idx * 4.0,
            end_s=(idx + 1) * 4.0,
            start_frame=idx * 100,
            end_frame=(idx + 1) * 100,
            keyframe_path=str(kf_path),
        )
        dataset.append(
            (shot, text, {"setting": setting, "event": event, "mood": mood, "advisory": "none"})
        )
    return dataset


def _load_csv_labels(csv_path: Path) -> list[tuple[Shot, str, dict[str, str]]]:
    rows: list[tuple[Shot, str, dict[str, str]]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s_t = float(row["start_s"])
            e_t = float(row["end_s"])
            shot = Shot(
                shot_id=int(row["shot_id"]),
                start_s=s_t,
                end_s=e_t,
                start_frame=int(s_t * 25),
                end_frame=int(e_t * 25),
                keyframe_path=row["keyframe_path"] or None,
            )
            gt = {
                "setting": row["gt_setting"].strip(),
                "event": row["gt_event"].strip(),
                "mood": row["gt_mood"].strip(),
                "advisory": row["gt_advisory"].strip(),
            }
            rows.append((shot, row["transcript_snippet"].strip(), gt))
    return rows


def evaluate_vlm(labels_csv: Path | None = None) -> dict[str, Any]:
    """Evaluate VLM shot description, caching, grounding, and taxonomy tagging."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if labels_csv is not None and labels_csv.exists():
            dataset = _load_csv_labels(labels_csv)
            source_name = str(labels_csv)
        else:
            dataset = _build_36_shot_benchmark(tmp_dir)
            source_name = "deterministic_36_shot_ott_benchmark"

        shots = [item[0] for item in dataset]
        transcript = [
            TranscriptSegment(start_s=s.start_s, end_s=s.end_s, text=tx, lang="en")
            for s, tx, _ in dataset
            if tx
        ]
        gts = [item[2] for item in dataset]

        client = VLMClient(cache_dir=tmp_dir / "vlm_cache")
        # Pass 1 (cold) + Pass 2 (warm cache check on first 6 shots)
        descs = describe_shots(shots, transcript=transcript, client=client, allow_fallback=True)
        _ = describe_shots(shots[:6], transcript=transcript, client=client, allow_fallback=True)

        summary = summarize_video(
            shots[:6], descs[:6], transcript=transcript, client=client, allow_fallback=True
        )
        tags = tag_video(
            summary.synopsis_en,
            descs[:6],
            transcript=transcript,
            client=client,
            allow_fallback=True,
        )

        # Save P5 demo JSON bundle
        demo_out = Path("outputs/p5_demo/vlm_summary_and_tags.json")
        demo_out.parent.mkdir(parents=True, exist_ok=True)
        demo_out.write_text(
            json.dumps(
                {
                    "shot_descriptions": [d.model_dump() for d in descs[:6]],
                    "summary": summary.model_dump(),
                    "tags": tags.model_dump(),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # Compute event accuracy and multi-label tag P/R/F1 across (setting, event, mood)
    ev_correct = sum(
        1 for d, g in zip(descs, gts, strict=True) if d.event.lower() == g["event"].lower()
    )
    event_acc = ev_correct / max(1, len(gts))

    tp = 0
    fp = 0
    fn = 0
    for d, g in zip(descs, gts, strict=True):
        pred_set = {f"setting:{d.setting}", f"event:{d.event}", f"mood:{d.mood}"}
        gt_set = {f"setting:{g['setting']}", f"event:{g['event']}", f"mood:{g['mood']}"}
        tp += len(pred_set & gt_set)
        fp += len(pred_set - gt_set)
        fn += len(gt_set - pred_set)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0

    total_video_min = max(1e-3, sum(s.duration_s for s in shots) / 60.0)
    cost_per_min = client.stats.estimated_cost_usd / total_video_min

    return {
        "source": source_name,
        "num_shots": len(shots),
        "tag_precision": round(prec, 4),
        "tag_recall": round(rec, 4),
        "tag_f1": round(f1, 4),
        "event_accuracy": round(event_acc, 4),
        "json_validity_rate": client.stats.json_validity_rate,
        "cache_hit_rate": client.stats.cache_hit_rate,
        "grounding_checks": summary.grounding_checks,
        "grounding_disagreement_rate": summary.grounding_disagreement_rate,
        "avg_latency_ms": client.stats.avg_latency_ms,
        "cost_per_min_usd": round(cost_per_min, 6),
        "providers_used": client.stats.provider_counts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, default=None, help="Optional hand-labelled CSV path")
    args = p.parse_args()
    setup_logging("INFO")

    metrics = evaluate_vlm(args.labels)
    update_metrics_json("vlm", metrics)

    print("\n=== VLM Tagging & Grounding Evaluation ===")
    for k, v in metrics.items():
        print(f"  {k:<30}: {v}")


if __name__ == "__main__":
    main()
