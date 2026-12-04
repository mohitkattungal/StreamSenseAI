"""Unit and integration tests for Phase P6 multimodal search, Qdrant/FAISS, MMR, and dedup."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from eval.eval_retrieval import _compute_ranking_metrics

from streamsense.audio.extract import save_wav
from streamsense.audio.fingerprint import FingerprintIndex
from streamsense.schemas import ShotMetadata
from streamsense.search.embeddings import (
    aggregate_video_embedding,
    compute_phash,
    embed_audio_mfcc_mel,
    l2_normalize,
    phash_similarity,
)
from streamsense.search.index import FaissStore, QdrantStore, VectorStore, create_vector_store
from streamsense.search.recommend import (
    detect_duplicate_upload,
    recommend_similar_clips,
    recommend_videos,
)


def _populate_synthetic_store(store: VectorStore) -> None:
    specs = [
        ("v1:0", "v1", [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0], "sports", "en", "aaaa1111bbbb2222"),
        ("v2:0", "v2", [0.95, 0.2, 0.0, 0.0], [0.9, 0.1, 0.0], "sports", "hi", "aaaa1111bbbb2223"),
        (
            "v3:0",
            "v3",
            [0.94, 0.22, 0.0, 0.0],
            [0.85, 0.2, 0.0],
            "sports",
            "en",
            "cccc3333dddd4444",
        ),
        ("v4:0", "v4", [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0], "news", "mr", "ffff0000eeee1111"),
    ]
    for pid, vid, vis, aud, genre, lang, phash in specs:
        vecs = {
            "visual": l2_normalize(np.array(vis, dtype=np.float32)),
            "audio": l2_normalize(np.array(aud, dtype=np.float32)),
            "text": l2_normalize(np.array(vis, dtype=np.float32)),
        }
        meta = ShotMetadata(
            video_id=vid,
            shot_id=0,
            start_s=0.0,
            end_s=4.0,
            language=lang,
            genres=[genre],
            tags=[genre],
            phash=phash,
        )
        store.upsert(pid, vecs, meta)


@pytest.mark.parametrize("backend", ["faiss", "qdrant"])
def test_vector_stores_upsert_search_filter_and_mmr(backend: str, tmp_path: Path) -> None:
    store = create_vector_store(backend)  # type: ignore[arg-type]
    _populate_synthetic_store(store)
    assert store.count() == 4

    # Filtered search by language='hi' returns only v2:0
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hi_hits = store.search("visual", q, top_k=5, filters={"language": "hi"})
    assert [h.video_id for h in hi_hits] == ["v2"]

    # Late-fusion clip-to-similar-clips
    sim_clips = recommend_similar_clips(store, "v1:0", top_k=3)
    assert sim_clips[0].video_id in {"v2", "v3"}
    assert all(h.point_id != "v1:0" for h in sim_clips)

    # Video-level MMR recommendation
    vid_recs = recommend_videos(store, "v1", top_k=3, lambda_mult=0.7)
    assert len(vid_recs) == 3
    assert vid_recs[0].video_id in {"v2", "v3"}

    if isinstance(store, FaissStore):
        saved_dir = store.save(tmp_path / "faiss_idx")
        reloaded = FaissStore.load(saved_dir)
        assert reloaded.count() == 4
        assert reloaded.get("v1:0") is not None
    elif isinstance(store, QdrantStore):
        assert store.get("v1:0") is not None
        assert len(store.all_records()) == 4


def test_embeddings_phash_pooling_and_duplicate_detection(tmp_path: Path) -> None:
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "a_bright.jpg"
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.rectangle(arr, (20, 20), (100, 100), (200, 180, 60), -1)
    cv2.imwrite(str(img1), arr)
    cv2.imwrite(str(img2), np.clip(arr.astype(np.int32) + 25, 0, 255).astype(np.uint8))

    h1 = compute_phash(img1)
    h2 = compute_phash(img2)
    assert len(h1) == 16
    assert phash_similarity(h1, h2) >= 0.85

    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav_arr = 0.5 * np.sin(2 * np.pi * 320 * t) + 0.1 * np.sin(2 * np.pi * 640 * t)
    emb = embed_audio_mfcc_mel(wav_arr, sr=sr)
    assert emb.shape == (120,)
    assert float(np.linalg.norm(emb)) == pytest.approx(1.0, abs=1e-4)

    pooled = aggregate_video_embedding([np.array([1.0, 0.0]), np.array([0.0, 1.0])])
    assert pooled.shape == (4,)

    # Duplicate upload detection fusing audio fingerprint + pHash
    fp_idx = FingerprintIndex()
    fp_idx.index_array("orig_vid", wav_arr, sr=sr)
    store = FaissStore()
    store.upsert(
        "orig_vid:0",
        {"visual": np.array([1.0, 0.0], dtype=np.float32)},
        ShotMetadata(video_id="orig_vid", shot_id=0, start_s=0.0, end_s=2.0, phash=h1),
    )
    q_wav = save_wav(tmp_path / "q.wav", wav_arr, sr)
    dups = detect_duplicate_upload(
        query_audio_path=q_wav,
        query_keyframes=[img2],
        fingerprint_index=fp_idx,
        vector_store=store,
        min_audio_score=1,
    )
    assert dups and dups[0].candidate_video_id == "orig_vid"
    assert dups[0].is_duplicate is True


def test_retrieval_ranking_metrics_helper() -> None:
    m = _compute_ranking_metrics(["a", "b", "c"], {"b"})
    assert m["r1"] == 0.0
    assert m["r5"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert 0.5 < m["ndcg10"] < 0.7
