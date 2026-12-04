"""Deterministic vector index rebuild script from processed shot metadata JSONL/JSON."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from streamsense.audio.extract import load_audio
from streamsense.logging_setup import setup_logging
from streamsense.schemas import ShotMetadata
from streamsense.search.embeddings import TextEmbedder, VisualEmbedder, compute_phash, embed_audio
from streamsense.search.index import FaissStore, QdrantStore

log = logging.getLogger("build_index")


def build_index_from_manifest(
    manifest_path: Path,
    *,
    backend: str = "faiss",
    out_dir: Path = Path("data/processed/vector_index"),
    qdrant_url: str | None = None,
    audio_backend: str = "mfcc_mel",
) -> int:
    """Deterministically rebuild a FAISS or Qdrant index from a JSON manifest of shots."""
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = sorted(records, key=lambda r: (str(r["video_id"]), int(r["shot_id"])))

    vis = VisualEmbedder()
    txt = TextEmbedder()
    store = (
        QdrantStore(url=qdrant_url, path=None if qdrant_url else out_dir / "qdrant")
        if backend == "qdrant"
        else FaissStore()
    )

    for rec in records:
        meta = ShotMetadata.model_validate(rec["metadata"])
        vecs = {}
        if meta.keyframe_path and Path(meta.keyframe_path).exists():
            vecs["visual"] = vis.embed_image(meta.keyframe_path)
            if not meta.phash:
                meta = meta.model_copy(update={"phash": compute_phash(meta.keyframe_path)})
        audio_path = rec.get("audio_path")
        if audio_path and Path(audio_path).exists():
            wav, sr = load_audio(audio_path, sr=16000, mono=True)
            vecs["audio"] = embed_audio(wav, sr=sr, backend=audio_backend)  # type: ignore[arg-type]
        text_blob = f"{meta.description} {meta.transcript}".strip()
        if text_blob:
            vecs["text"] = txt.embed(text_blob)

        point_id = f"{meta.video_id}:{meta.shot_id}"
        store.upsert(point_id, vecs, meta)

    if isinstance(store, FaissStore):
        store.save(out_dir / "faiss")
    log.info("Built %s vector index with %d point(s)", backend, store.count())
    return store.count()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="JSON list of shot records")
    p.add_argument("--backend", choices=["faiss", "qdrant"], default="faiss")
    p.add_argument("--out-dir", type=Path, default=Path("data/processed/vector_index"))
    p.add_argument("--qdrant-url", default=None)
    args = p.parse_args()
    setup_logging("INFO")
    build_index_from_manifest(
        args.manifest,
        backend=args.backend,
        out_dir=args.out_dir,
        qdrant_url=args.qdrant_url,
    )


if __name__ == "__main__":
    main()
