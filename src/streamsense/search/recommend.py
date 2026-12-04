"""Multimodal search, late-fusion similarity, MMR video recommendation, and duplicate detection.

Why this design:
    * Text-to-clip queries ("crowd celebrating at night") use OpenCLIP's shared
      vision-language tower, while clip-to-clip ("more like this") uses **late fusion**
      of visual, audio, and text cosine scores so each modality's weight is tunable.
    * Video-level recommendations pool shot vectors (mean + max pooling) and apply
      **Maximal Marginal Relevance (MMR)** to balance relevance with catalogue diversity.
    * Near-duplicate / re-upload detection fuses Shazam-style audio landmark votes
      (Module 4) with DCT perceptual-hash (pHash) frame similarity.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.schemas import DuplicateMatch, SearchHit, ShotMetadata, VideoRecommendation
from streamsense.search.embeddings import (
    TextEmbedder,
    VisualEmbedder,
    aggregate_video_embedding,
    compute_phash,
    l2_normalize,
    phash_similarity,
)
from streamsense.search.index import VectorStore, _matches_filters

log = logging.getLogger(__name__)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def search_text_to_clip(
    store: VectorStore,
    query: str,
    *,
    visual_embedder: VisualEmbedder | None = None,
    text_embedder: TextEmbedder | None = None,
    visual_weight: float = 0.7,
    text_weight: float = 0.3,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
) -> list[SearchHit]:
    """Retrieve shots matching a natural-language ``query`` via CLIP (+ optional text fusion)."""
    if store.count() == 0:
        return []

    k_fetch = max(top_k * 3, 25)
    fused: dict[str, float] = defaultdict(float)
    meta_map: dict[str, SearchHit] = {}
    used_weight = 0.0

    if visual_weight > 0 and visual_embedder is not None:
        v_vec = visual_embedder.embed_text(query)
        v_hits = store.search("visual", v_vec, top_k=k_fetch, filters=filters)
        if v_hits:
            used_weight += visual_weight
            for h in v_hits:
                fused[h.point_id] += visual_weight * h.score
                meta_map[h.point_id] = h

    if text_weight > 0 and text_embedder is not None:
        t_vec = text_embedder.embed(query)
        t_hits = store.search("text", t_vec, top_k=k_fetch, filters=filters)
        if t_hits:
            used_weight += text_weight
            for h in t_hits:
                fused[h.point_id] += text_weight * h.score
                meta_map.setdefault(h.point_id, h)

    if not meta_map:
        return []

    denom = max(used_weight, 1e-6)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        meta_map[pid].model_copy(update={"score": round(score / denom, 5)}) for pid, score in ranked
    ]


def recommend_similar_clips(
    store: VectorStore,
    query_point_id: str,
    *,
    weights: dict[str, float] | None = None,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    exclude_same_video: bool = False,
) -> list[SearchHit]:
    """Late-fusion clip-to-clip 'more like this' retrieval over visual/audio/text spaces."""
    entry = store.get(query_point_id)
    if entry is None:
        raise KeyError(f"Point not found in vector store: {query_point_id!r}")
    q_vecs, q_meta = entry

    w_map = weights or {"visual": 0.45, "audio": 0.25, "text": 0.30}
    k_fetch = max(top_k * 4, 40)

    fused: dict[str, float] = defaultdict(float)
    hits_by_id: dict[str, SearchHit] = {}
    total_w = 0.0

    for space, weight in w_map.items():
        if weight <= 0 or space not in q_vecs or q_vecs[space].size == 0:
            continue
        space_hits = store.search(space, q_vecs[space], top_k=k_fetch, filters=filters)
        if not space_hits:
            continue
        total_w += weight
        for h in space_hits:
            if h.point_id == query_point_id:
                continue
            if exclude_same_video and h.video_id == q_meta.video_id:
                continue
            fused[h.point_id] += weight * h.score
            hits_by_id.setdefault(h.point_id, h)

    if not hits_by_id:
        return []
    denom = max(total_w, 1e-6)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        hits_by_id[pid].model_copy(update={"score": round(score / denom, 5)})
        for pid, score in ranked
    ]


def recommend_videos(
    store: VectorStore,
    seed_video_id: str,
    *,
    weights: dict[str, float] | None = None,
    top_k: int = 5,
    lambda_mult: float = 0.7,
    filters: dict[str, Any] | None = None,
) -> list[VideoRecommendation]:
    """Video-level recommendations using mean+max shot pooling and MMR diversity re-ranking."""
    records = store.all_records()
    if not records:
        return []

    w_map = weights or {"visual": 0.45, "audio": 0.25, "text": 0.30}
    by_video: dict[str, list[tuple[dict[str, np.ndarray], ShotMetadata]]] = defaultdict(list)
    for _pid, vecs, meta in records:
        by_video[meta.video_id].append((vecs, meta))

    if seed_video_id not in by_video:
        raise KeyError(f"Seed video_id not found in store: {seed_video_id!r}")

    def _pool_video(items: list[tuple[dict[str, np.ndarray], ShotMetadata]]) -> np.ndarray:
        parts: list[np.ndarray] = []
        for space, w in w_map.items():
            if w <= 0:
                continue
            vecs = [v[space] for v, _ in items if space in v and v[space].size > 0]
            if vecs:
                pooled = aggregate_video_embedding(vecs)
                parts.append(pooled * np.sqrt(w))
        return l2_normalize(np.concatenate(parts)) if parts else np.zeros(1, dtype=np.float32)

    seed_vec = _pool_video(by_video[seed_video_id])
    candidates: list[tuple[str, float, np.ndarray, list[str], str, int]] = []

    for vid, items in by_video.items():
        if vid == seed_video_id:
            continue
        genres = sorted({g for _, m in items for g in m.genres})
        lang = items[0][1].language
        sample_payload = {"video_id": vid, "genres": genres, "language": lang}
        if not _matches_filters(sample_payload, filters):
            continue
        v_vec = _pool_video(items)
        rel = _cosine(seed_vec, v_vec)
        candidates.append((vid, rel, v_vec, genres, lang, len(items)))

    if not candidates:
        return []

    # Maximal Marginal Relevance (MMR) greedy selection
    selected: list[VideoRecommendation] = []
    selected_vecs: list[np.ndarray] = []
    remaining = list(candidates)

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = -1e9
        for idx, (_vid, rel, vec, _g, _lang, _n) in enumerate(remaining):
            red = max((_cosine(vec, sv) for sv in selected_vecs), default=0.0)
            mmr = lambda_mult * rel - (1.0 - lambda_mult) * red
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        vid, rel, vec, genres, lang, n_shots = remaining.pop(best_idx)
        selected_vecs.append(vec)
        selected.append(
            VideoRecommendation(
                video_id=vid,
                score=round(rel, 5),
                mmr_score=round(best_mmr, 5),
                genres=genres,
                language=lang,
                num_shots=n_shots,
            )
        )
    return selected


def detect_duplicate_upload(
    *,
    query_audio_path: str | Path | None = None,
    query_keyframes: Sequence[str | Path] = (),
    fingerprint_index: FingerprintIndex | None = None,
    vector_store: VectorStore | None = None,
    min_audio_score: int = 8,
    min_phash_sim: float = 0.85,
    dup_threshold: float = 0.65,
    top_k: int = 5,
) -> list[DuplicateMatch]:
    """Detect near-duplicate or re-uploaded videos fusing audio fingerprint + visual pHash."""
    audio_scores: dict[str, int] = {}
    if query_audio_path is not None and fingerprint_index is not None:
        fp_hits = fingerprint_index.identify(query_audio_path, top_k=top_k * 2, min_score=1)
        for hit in fp_hits:
            audio_scores[hit.track_id] = max(audio_scores.get(hit.track_id, 0), hit.score)

    q_phashes = [compute_phash(p) for p in query_keyframes if Path(p).exists()]
    phash_sims: dict[str, float] = {}
    if q_phashes and vector_store is not None:
        for _pid, _vecs, meta in vector_store.all_records():
            if not meta.phash:
                continue
            best = max(phash_similarity(qh, meta.phash) for qh in q_phashes)
            phash_sims[meta.video_id] = max(phash_sims.get(meta.video_id, 0.0), best)

    candidates = sorted(set(audio_scores) | set(phash_sims))
    max_a = max(audio_scores.values(), default=1)
    results: list[DuplicateMatch] = []

    for vid in candidates:
        a_sc = audio_scores.get(vid, 0)
        p_sim = phash_sims.get(vid, 0.0)
        a_norm = min(1.0, a_sc / float(max(max_a, min_audio_score))) if a_sc > 0 else 0.0
        if a_sc > 0 and q_phashes:
            combined = 0.6 * a_norm + 0.4 * p_sim
        elif a_sc > 0:
            combined = a_norm
        else:
            combined = p_sim
        is_dup = a_sc >= min_audio_score or p_sim >= min_phash_sim or combined >= dup_threshold
        results.append(
            DuplicateMatch(
                candidate_video_id=vid,
                audio_score=a_sc,
                visual_phash_similarity=round(p_sim, 4),
                combined_score=round(combined, 4),
                is_duplicate=is_dup,
            )
        )

    results.sort(key=lambda r: r.combined_score, reverse=True)
    return results[:top_k]
