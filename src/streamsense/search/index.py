"""Unified VectorStore abstraction backed by Qdrant (HNSW) and FAISS (HNSW/FlatIP).

Why this design:
    * Separating the retrieval interface (``VectorStore``) from the storage backend
      lets local laptops, CI, and Google Colab run with zero external services via
      ``FaissStore`` or embedded ``QdrantStore(':memory:')``, while Docker deployments
      point ``QdrantStore`` at ``http://qdrant:6333`` without changing application code.
    * Named vector spaces (``visual``, ``audio``, ``text``) keep each modality cleanly
      queryable on its native dimensionality alongside filterable OTT metadata.
"""

from __future__ import annotations

import json
import logging
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np

from streamsense.schemas import SearchHit, ShotMetadata
from streamsense.search.embeddings import l2_normalize

log = logging.getLogger(__name__)

StoreBackend = Literal["qdrant", "faiss"]


def _matches_filters(payload: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Evaluate OTT payload filter predicates against a point's metadata dict."""
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None:
            continue
        actual = payload.get(key)
        if isinstance(expected, list | tuple | set):
            exp_set = set(expected)
            if isinstance(actual, list):
                if not (set(actual) & exp_set):
                    return False
            elif actual not in exp_set:
                return False
        else:
            if isinstance(actual, list):
                if expected not in actual:
                    return False
            elif actual != expected:
                return False
    return True


def _deterministic_uuid(point_id: str) -> str:
    """Convert any string point_id into a deterministic UUID string for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, point_id))


class VectorStore(ABC):
    """Abstract multimodal shot vector index supporting named vector spaces + filters."""

    @abstractmethod
    def upsert(
        self,
        point_id: str,
        vectors: dict[str, np.ndarray],
        metadata: ShotMetadata,
    ) -> None:
        """Insert or update a shot with its named modality vectors and metadata."""

    @abstractmethod
    def search(
        self,
        space: str,
        query_vec: np.ndarray,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search ``space`` by cosine similarity with optional metadata filters."""

    @abstractmethod
    def get(self, point_id: str) -> tuple[dict[str, np.ndarray], ShotMetadata] | None:
        """Retrieve stored vectors and metadata for ``point_id``."""

    @abstractmethod
    def all_records(self) -> list[tuple[str, dict[str, np.ndarray], ShotMetadata]]:
        """Return all stored ``(point_id, vectors, metadata)`` entries."""

    @abstractmethod
    def count(self) -> int:
        """Number of indexed points."""


class FaissStore(VectorStore):
    """FAISS HNSW inner-product vector store with JSON metadata persistence."""

    def __init__(self, *, use_hnsw: bool = True, hnsw_m: int = 32) -> None:
        self.use_hnsw = use_hnsw
        self.hnsw_m = hnsw_m
        self._indices: dict[str, faiss.Index] = {}
        self._dims: dict[str, int] = {}
        self._id_maps: dict[str, list[str]] = {}
        self._vectors: dict[str, dict[str, np.ndarray]] = {}
        self._metadata: dict[str, ShotMetadata] = {}

    def _ensure_index(self, space: str, dim: int) -> faiss.Index:
        if space not in self._indices:
            idx: faiss.Index
            if self.use_hnsw:
                idx = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            else:
                idx = faiss.IndexFlatIP(dim)
            self._indices[space] = idx
            self._dims[space] = dim
            self._id_maps[space] = []
        return self._indices[space]

    def _rebuild_space(self, space: str) -> None:
        if space not in self._dims:
            return
        dim = self._dims[space]
        del self._indices[space]
        idx = self._ensure_index(space, dim)
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        for pid, vec_map in self._vectors.items():
            if space in vec_map:
                ids.append(pid)
                vecs.append(l2_normalize(vec_map[space]))
        if vecs:
            idx.add(np.vstack(vecs).astype(np.float32))
        self._id_maps[space] = ids

    def upsert(
        self,
        point_id: str,
        vectors: dict[str, np.ndarray],
        metadata: ShotMetadata,
    ) -> None:
        is_update = point_id in self._metadata
        norm_vecs = {k: l2_normalize(v) for k, v in vectors.items() if v.size > 0}
        self._vectors[point_id] = norm_vecs
        self._metadata[point_id] = metadata

        if is_update:
            for space in norm_vecs:
                self._ensure_index(space, len(norm_vecs[space]))
                self._rebuild_space(space)
            return

        for space, vec in norm_vecs.items():
            idx = self._ensure_index(space, len(vec))
            idx.add(vec.reshape(1, -1).astype(np.float32))
            self._id_maps[space].append(point_id)

    def search(
        self,
        space: str,
        query_vec: np.ndarray,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if space not in self._indices or self._indices[space].ntotal == 0:
            return []
        idx = self._indices[space]
        q = l2_normalize(query_vec).reshape(1, -1).astype(np.float32)
        total = idx.ntotal
        k_fetch = total if filters else min(total, max(top_k, 1))
        scores, indices = idx.search(q, k_fetch)

        hits: list[SearchHit] = []
        seen: set[str] = set()
        id_list = self._id_maps[space]
        for score, pos in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
            if pos < 0 or pos >= len(id_list):
                continue
            pid = id_list[pos]
            if pid in seen:
                continue
            seen.add(pid)
            meta = self._metadata[pid]
            payload = meta.model_dump()
            if not _matches_filters(payload, filters):
                continue
            hits.append(
                SearchHit(
                    point_id=pid,
                    video_id=meta.video_id,
                    shot_id=meta.shot_id,
                    score=round(float(score), 5),
                    start_s=meta.start_s,
                    end_s=meta.end_s,
                    metadata=payload,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def get(self, point_id: str) -> tuple[dict[str, np.ndarray], ShotMetadata] | None:
        if point_id not in self._metadata:
            return None
        return dict(self._vectors[point_id]), self._metadata[point_id]

    def all_records(self) -> list[tuple[str, dict[str, np.ndarray], ShotMetadata]]:
        return [
            (pid, dict(self._vectors[pid]), self._metadata[pid]) for pid in sorted(self._metadata)
        ]

    def count(self) -> int:
        return len(self._metadata)

    def save(self, out_dir: str | Path) -> Path:
        """Persist FAISS indices and JSON metadata to ``out_dir``."""
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for space, idx in self._indices.items():
            faiss.write_index(idx, str(dst / f"{space}.faiss"))
        meta_blob = {
            "dims": self._dims,
            "id_maps": self._id_maps,
            "metadata": {pid: m.model_dump() for pid, m in self._metadata.items()},
            "vectors": {
                pid: {sp: vec.tolist() for sp, vec in vmap.items()}
                for pid, vmap in self._vectors.items()
            },
        }
        (dst / "store.json").write_text(json.dumps(meta_blob), encoding="utf-8")
        return dst

    @classmethod
    def load(cls, in_dir: str | Path) -> FaissStore:
        """Load a persisted :class:`FaissStore` from ``in_dir``."""
        src = Path(in_dir)
        blob = json.loads((src / "store.json").read_text(encoding="utf-8"))
        store = cls()
        store._dims = {k: int(v) for k, v in blob["dims"].items()}
        store._id_maps = {k: list(v) for k, v in blob["id_maps"].items()}
        store._metadata = {
            pid: ShotMetadata.model_validate(m) for pid, m in blob["metadata"].items()
        }
        store._vectors = {
            pid: {sp: np.asarray(vec, dtype=np.float32) for sp, vec in vmap.items()}
            for pid, vmap in blob["vectors"].items()
        }
        for space in store._dims:
            fpath = src / f"{space}.faiss"
            if fpath.exists():
                store._indices[space] = faiss.read_index(str(fpath))
        return store


class QdrantStore(VectorStore):
    """Qdrant named-vector store (supports ``:memory:``, local path, or remote Qdrant URL)."""

    def __init__(
        self,
        *,
        collection_name: str = "streamsense_shots",
        url: str | None = None,
        path: str | Path | None = None,
        vector_dims: dict[str, int] | None = None,
    ) -> None:
        from qdrant_client import QdrantClient

        self.collection_name = collection_name
        if path is not None:
            self.client = QdrantClient(path=str(path))
        elif url is not None:
            self.client = QdrantClient(url=url, timeout=10)
        else:
            self.client = QdrantClient(location=":memory:")
        self._vector_dims = dict(vector_dims or {})
        self._collection_ready = False
        if self._vector_dims:
            self._ensure_collection(self._vector_dims)

    def _ensure_collection(self, dims: dict[str, int]) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self._collection_ready:
            return
        if not self.client.collection_exists(self.collection_name):
            vectors_cfg = {
                name: VectorParams(size=dim, distance=Distance.COSINE) for name, dim in dims.items()
            }
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=vectors_cfg,
            )
        self._vector_dims = dims
        self._collection_ready = True

    def upsert(
        self,
        point_id: str,
        vectors: dict[str, np.ndarray],
        metadata: ShotMetadata,
    ) -> None:
        from qdrant_client.models import PointStruct

        norm_vecs = {k: l2_normalize(v).tolist() for k, v in vectors.items() if v.size > 0}
        if not self._collection_ready:
            self._ensure_collection({k: len(v) for k, v in norm_vecs.items()})
        payload = metadata.model_dump()
        payload["_point_id"] = point_id
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=_deterministic_uuid(point_id),
                    vector=norm_vecs,
                    payload=payload,
                )
            ],
        )

    def _build_qdrant_filter(self, filters: dict[str, Any] | None) -> Any:
        if not filters:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        conditions: list[Any] = []
        for k, v in filters.items():
            if v is None:
                continue
            if isinstance(v, list | tuple | set):
                conditions.append(FieldCondition(key=k, match=MatchAny(any=list(v))))
            else:
                conditions.append(FieldCondition(key=k, match=MatchValue(value=v)))
        return Filter(must=conditions) if conditions else None

    def search(
        self,
        space: str,
        query_vec: np.ndarray,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        if not self._collection_ready and not self.client.collection_exists(self.collection_name):
            return []
        self._collection_ready = True
        q_filter = self._build_qdrant_filter(filters)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=l2_normalize(query_vec).tolist(),
            using=space,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            pid = str(payload.pop("_point_id", pt.id))
            meta = ShotMetadata.model_validate(payload)
            hits.append(
                SearchHit(
                    point_id=pid,
                    video_id=meta.video_id,
                    shot_id=meta.shot_id,
                    score=round(float(pt.score), 5),
                    start_s=meta.start_s,
                    end_s=meta.end_s,
                    metadata=meta.model_dump(),
                )
            )
        return hits

    def get(self, point_id: str) -> tuple[dict[str, np.ndarray], ShotMetadata] | None:
        if not self._collection_ready:
            return None
        pts = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[_deterministic_uuid(point_id)],
            with_vectors=True,
            with_payload=True,
        )
        if not pts:
            return None
        pt = pts[0]
        payload = dict(pt.payload or {})
        payload.pop("_point_id", None)
        meta = ShotMetadata.model_validate(payload)
        vec_dict = pt.vector if isinstance(pt.vector, dict) else {}
        vecs = {k: np.asarray(v, dtype=np.float32) for k, v in vec_dict.items()}
        return vecs, meta

    def all_records(self) -> list[tuple[str, dict[str, np.ndarray], ShotMetadata]]:
        if not self._collection_ready:
            return []
        records: list[tuple[str, dict[str, np.ndarray], ShotMetadata]] = []
        offset = None
        while True:
            pts, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_vectors=True,
                with_payload=True,
            )
            for pt in pts:
                payload = dict(pt.payload or {})
                pid = str(payload.pop("_point_id", pt.id))
                meta = ShotMetadata.model_validate(payload)
                vec_dict = pt.vector if isinstance(pt.vector, dict) else {}
                vecs = {k: np.asarray(v, dtype=np.float32) for k, v in vec_dict.items()}
                records.append((pid, vecs, meta))
            if next_offset is None:
                break
            offset = next_offset
        return records

    def count(self) -> int:
        if not self._collection_ready and not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name).count)


def create_vector_store(
    backend: StoreBackend = "qdrant",
    *,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    collection_name: str = "streamsense_shots",
    fallback_to_faiss: bool = True,
) -> VectorStore:
    """Instantiate Qdrant or FAISS store, falling back to FAISS if remote Qdrant is unreachable."""
    if backend == "faiss":
        return FaissStore()
    try:
        store = QdrantStore(
            collection_name=collection_name,
            url=qdrant_url,
            path=qdrant_path,
        )
        if qdrant_url is not None:
            # Verify connectivity immediately so offline laptops fall back cleanly
            store.client.get_collections()
        return store
    except Exception as exc:
        if not fallback_to_faiss:
            raise
        log.warning("Qdrant unavailable (%s); falling back to FaissStore", exc)
        return FaissStore()
