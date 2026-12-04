"""Similarity search and recommendation: multimodal embeddings, vector stores, MMR, dedup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamsense.search.embeddings import (
        TextEmbedder,
        VisualEmbedder,
        aggregate_video_embedding,
        compute_phash,
        embed_audio,
        embed_audio_mfcc_mel,
        l2_normalize,
        phash_similarity,
    )
    from streamsense.search.index import FaissStore, QdrantStore, VectorStore, create_vector_store
    from streamsense.search.recommend import (
        detect_duplicate_upload,
        recommend_similar_clips,
        recommend_videos,
        search_text_to_clip,
    )

_EXPORTS: dict[str, str] = {
    "TextEmbedder": "streamsense.search.embeddings",
    "VisualEmbedder": "streamsense.search.embeddings",
    "aggregate_video_embedding": "streamsense.search.embeddings",
    "compute_phash": "streamsense.search.embeddings",
    "embed_audio": "streamsense.search.embeddings",
    "embed_audio_mfcc_mel": "streamsense.search.embeddings",
    "l2_normalize": "streamsense.search.embeddings",
    "phash_similarity": "streamsense.search.embeddings",
    "FaissStore": "streamsense.search.index",
    "QdrantStore": "streamsense.search.index",
    "VectorStore": "streamsense.search.index",
    "create_vector_store": "streamsense.search.index",
    "detect_duplicate_upload": "streamsense.search.recommend",
    "recommend_similar_clips": "streamsense.search.recommend",
    "recommend_videos": "streamsense.search.recommend",
    "search_text_to_clip": "streamsense.search.recommend",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = __import__(module_name, fromlist=[name])
    return getattr(mod, name)


__all__ = [
    "FaissStore",
    "QdrantStore",
    "TextEmbedder",
    "VectorStore",
    "VisualEmbedder",
    "aggregate_video_embedding",
    "compute_phash",
    "create_vector_store",
    "detect_duplicate_upload",
    "embed_audio",
    "embed_audio_mfcc_mel",
    "l2_normalize",
    "phash_similarity",
    "recommend_similar_clips",
    "recommend_videos",
    "search_text_to_clip",
]
