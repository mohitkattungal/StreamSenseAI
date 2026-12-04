"""Evaluate multimodal retrieval ablation (visual vs audio vs text vs fused) on 20 queries.

Reports Recall@1, Recall@5, Recall@10, MRR, and nDCG@10 into ``reports/metrics.json``.
"""

from __future__ import annotations

import argparse
import logging
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval._metrics_io import update_metrics_json
from streamsense.logging_setup import setup_logging
from streamsense.schemas import ShotMetadata
from streamsense.search.embeddings import (
    TextEmbedder,
    VisualEmbedder,
    compute_phash,
    embed_audio_mfcc_mel,
)
from streamsense.search.index import FaissStore
from streamsense.search.recommend import recommend_similar_clips

log = logging.getLogger("eval_retrieval")

# 8 OTT themes x 3 clip variants = 24 clips across 24 videos; 20 queries evaluate retrieval.
THEMES: list[dict[str, Any]] = [
    {
        "name": "cricket_wicket",
        "genre": "sports",
        "bgr": (40, 145, 45),
        "freq": 280.0,
        "text": "Cricket fast bowler hits the stumps for a clean wicket in the stadium.",
        "shape": "stumps",
    },
    {
        "name": "cricket_six",
        "genre": "sports",
        "bgr": (50, 160, 55),
        "freq": 340.0,
        "text": "Batsman smashes a massive six into the cheering stadium crowd at night.",
        "shape": "arc",
    },
    {
        "name": "football_goal",
        "genre": "sports",
        "bgr": (35, 130, 50),
        "freq": 420.0,
        "text": "Striker scores a dramatic penalty goal into the top corner of the net.",
        "shape": "goal",
    },
    {
        "name": "studio_news",
        "genre": "news",
        "bgr": (175, 95, 35),
        "freq": 190.0,
        "text": "News anchor delivers breaking headlines from a bright television studio desk.",
        "shape": "desk",
    },
    {
        "name": "highway_chase",
        "genre": "action",
        "bgr": (95, 95, 110),
        "freq": 520.0,
        "text": "High speed car chase racing down an asphalt highway under streetlights.",
        "shape": "road",
    },
    {
        "name": "concert_stage",
        "genre": "music_performance",
        "bgr": (160, 40, 140),
        "freq": 660.0,
        "text": "Live rock concert on stage with purple spotlights and singing audience.",
        "shape": "stage",
    },
    {
        "name": "cooking_kitchen",
        "genre": "educational",
        "bgr": (75, 145, 210),
        "freq": 240.0,
        "text": "Chef chopping fresh vegetables and simmering curry in a warm kitchen.",
        "shape": "pan",
    },
    {
        "name": "ocean_doc",
        "genre": "documentary",
        "bgr": (185, 130, 30),
        "freq": 145.0,
        "text": "Underwater wildlife documentary showing coral reefs and swimming sea turtles.",
        "shape": "waves",
    },
]


def _render_theme_frame(theme: dict[str, Any], variant: int, out_path: Path) -> None:
    img = np.full((224, 320, 3), theme["bgr"], dtype=np.uint8)
    rng = np.random.default_rng(100 * variant + int(theme["freq"]))
    shape = theme["shape"]
    if shape == "stumps":
        for x in (135, 155, 175):
            cv2.rectangle(img, (x, 90), (x + 6, 185), (235, 235, 220), -1)
    elif shape == "arc":
        cv2.circle(img, (160 + variant * 10, 75), 16, (255, 255, 255), -1)
        cv2.ellipse(img, (160, 180), (110, 45), 0, 180, 360, (240, 220, 80), 3)
    elif shape == "goal":
        cv2.rectangle(img, (75, 65), (245, 175), (255, 255, 255), 3)
        cv2.circle(img, (160, 130), 14, (240, 240, 240), -1)
    elif shape == "desk":
        cv2.rectangle(img, (50, 135), (270, 200), (220, 225, 235), -1)
        cv2.circle(img, (160, 90), 26, (210, 180, 155), -1)
    elif shape == "road":
        cv2.line(img, (60, 220), (140, 90), (220, 220, 220), 3)
        cv2.line(img, (260, 220), (180, 90), (220, 220, 220), 3)
        cv2.rectangle(img, (130, 145), (190, 175), (30, 40, 210), -1)
    elif shape == "stage":
        for x in (80, 160, 240):
            cv2.line(img, (x, 0), (160, 180), (255, 180, 255), 3)
    elif shape == "pan":
        cv2.circle(img, (160, 130), 48, (50, 50, 55), -1)
        cv2.circle(img, (160, 130), 34, (40, 165, 245), -1)
    else:
        for y in (70, 115, 160):
            cv2.line(img, (20, y), (300, y + int(rng.integers(-8, 9))), (245, 220, 160), 3)
    noise = rng.normal(0, 6.0, size=img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_path), img)


def _synth_theme_audio(freq: float, variant: int, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(int(freq) + variant)
    f_jit = freq * (1.0 + 0.02 * (variant - 1))
    sig = (
        0.5 * np.sin(2 * np.pi * f_jit * t)
        + 0.25 * np.sin(2 * np.pi * (f_jit * 1.5) * t)
        + 0.05 * rng.normal(0, 1, size=len(t)).astype(np.float32)
    )
    return sig.astype(np.float32)


def _compute_ranking_metrics(
    ranked_ids: list[str],
    relevant_ids: set[str],
) -> dict[str, float]:
    r1 = 1.0 if (ranked_ids and ranked_ids[0] in relevant_ids) else 0.0
    r5 = 1.0 if any(pid in relevant_ids for pid in ranked_ids[:5]) else 0.0
    r10 = 1.0 if any(pid in relevant_ids for pid in ranked_ids[:10]) else 0.0

    mrr = 0.0
    for rank, pid in enumerate(ranked_ids, start=1):
        if pid in relevant_ids:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, pid in enumerate(ranked_ids[:10], start=1):
        if pid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(10, len(relevant_ids))
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg10 = dcg / idcg if idcg > 0 else 0.0
    return {"r1": r1, "r5": r5, "r10": r10, "mrr": mrr, "ndcg10": ndcg10}


def evaluate_retrieval_ablation() -> dict[str, Any]:
    """Build 24 multimodal clips and evaluate 20 clip-to-clip queries across 4 weight modes."""
    vis = VisualEmbedder()
    txt = TextEmbedder()
    store = FaissStore(use_hnsw=False)  # Exact inner product for clean ablation comparison

    clip_themes: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for _t_idx, theme in enumerate(THEMES):
            for v_idx in range(3):
                vid = f"vid_{theme['name']}_{v_idx}"
                pid = f"{vid}:0"
                kf = tmp_dir / f"{vid}.jpg"
                _render_theme_frame(theme, v_idx, kf)
                wav = _synth_theme_audio(float(theme["freq"]), v_idx)
                desc = f"{theme['text']} (clip {v_idx + 1})"

                vecs = {
                    "visual": vis.embed_image(kf),
                    "audio": embed_audio_mfcc_mel(wav, sr=16000),
                    "text": txt.embed(desc),
                }
                meta = ShotMetadata(
                    video_id=vid,
                    shot_id=0,
                    start_s=0.0,
                    end_s=4.0,
                    language="en",
                    genres=[str(theme["genre"])],
                    tags=[str(theme["name"])],
                    keyframe_path=str(kf),
                    description=desc,
                    phash=compute_phash(kf),
                )
                store.upsert(pid, vecs, meta)
                clip_themes[pid] = str(theme["name"])

    # Use first 20 clips as queries; relevant items are the other 2 clips of the same theme.
    query_pids = sorted(clip_themes)[:20]
    modes: dict[str, dict[str, float]] = {
        "visual_only": {"visual": 1.0, "audio": 0.0, "text": 0.0},
        "audio_only": {"visual": 0.0, "audio": 1.0, "text": 0.0},
        "text_only": {"visual": 0.0, "audio": 0.0, "text": 1.0},
        "multimodal_fused": {"visual": 0.45, "audio": 0.25, "text": 0.30},
    }

    ablation: dict[str, dict[str, float]] = {}
    for mode_name, weights in modes.items():
        per_q: list[dict[str, float]] = []
        for q_pid in query_pids:
            q_theme = clip_themes[q_pid]
            relevant = {p for p, th in clip_themes.items() if th == q_theme and p != q_pid}
            hits = recommend_similar_clips(store, q_pid, weights=weights, top_k=10)
            ranked = [h.point_id for h in hits]
            per_q.append(_compute_ranking_metrics(ranked, relevant))

        n = float(len(per_q))
        ablation[mode_name] = {
            "recall_at_1": round(sum(x["r1"] for x in per_q) / n, 4),
            "recall_at_5": round(sum(x["r5"] for x in per_q) / n, 4),
            "recall_at_10": round(sum(x["r10"] for x in per_q) / n, 4),
            "mrr": round(sum(x["mrr"] for x in per_q) / n, 4),
            "ndcg_at_10": round(sum(x["ndcg10"] for x in per_q) / n, 4),
        }

    return {
        "num_clips": store.count(),
        "num_queries": len(query_pids),
        "visual_model": "open_clip ViT-B-32 (laion2b_s34b_b79k)",
        "text_model": "sentence-transformers/all-MiniLM-L6-v2",
        "audio_model": "mfcc_mel_120d",
        "ablation": ablation,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    _ = p.parse_args()
    setup_logging("INFO")

    payload = evaluate_retrieval_ablation()
    update_metrics_json("retrieval", payload)

    print(
        f"\n=== Multimodal Retrieval Ablation ({payload['num_clips']} clips, "
        f"{payload['num_queries']} queries) ==="
    )
    print(f"{'Mode':<18} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'MRR':>8} {'nDCG@10':>9}")
    print("-" * 63)
    for mode, m in payload["ablation"].items():
        print(
            f"{mode:<18} {m['recall_at_1']:>8.4f} {m['recall_at_5']:>8.4f} "
            f"{m['recall_at_10']:>8.4f} {m['mrr']:>8.4f} {m['ndcg_at_10']:>9.4f}"
        )


if __name__ == "__main__":
    main()
