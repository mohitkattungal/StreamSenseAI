"""Controlled-vocabulary OTT metadata tagging with out-of-taxonomy embedding mapping.

Why this design:
    * Free-form LLM tags fragment OTT catalogue search (e.g. ``'exciting'`` vs
      ``'thrilling'`` vs ``'high_energy'``).
    * Enforcing ``configs/taxonomy.yaml`` rejects hallucinated tags and maps near-miss
      terms to the closest canonical vocabulary item via cosine similarity.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from streamsense.config import REPO_ROOT
from streamsense.schemas import EntityTags, ShotDescription, TranscriptSegment, VideoMetadataTags
from streamsense.vlm.adapter import VLMClient
from streamsense.vlm.prompts import build_tagging_prompt

log = logging.getLogger(__name__)

DEFAULT_TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"
TextEmbedFn = Callable[[str], np.ndarray]


def load_taxonomy(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load controlled-vocabulary lists from ``configs/taxonomy.yaml``."""
    tax_path = Path(path) if path else DEFAULT_TAXONOMY_PATH
    data: dict[str, list[str]] = yaml.safe_load(tax_path.read_text(encoding="utf-8"))
    return data


def _char_ngram_vector(text: str, *, dims: int = 256) -> np.ndarray:
    """Lightweight deterministic char 3-gram hash embedding for taxonomy matching."""
    cleaned = f" {text.lower().replace('_', ' ').strip()} "
    vec = np.zeros(dims, dtype=np.float32)
    if len(cleaned) < 3:
        return vec
    for i in range(len(cleaned) - 2):
        gram = cleaned[i : i + 3]
        idx = sum(ord(ch) * (31**k) for k, ch in enumerate(gram)) % dims
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def map_tag_to_vocabulary(
    raw_tag: str,
    allowed: Sequence[str],
    *,
    min_similarity: float = 0.22,
    embed_fn: TextEmbedFn | None = None,
) -> tuple[str | None, bool]:
    """Validate ``raw_tag`` against ``allowed``, mapping out-of-vocab tags to nearest match.

    Returns ``(canonical_tag_or_None, was_remapped)``.
    """
    if not allowed:
        return None, False
    norm_raw = raw_tag.strip().lower().replace(" ", "_").replace("-", "_")
    allowed_map = {a.lower(): a for a in allowed}
    if norm_raw in allowed_map:
        return allowed_map[norm_raw], False

    vec_fn = embed_fn or _char_ngram_vector
    q_vec = vec_fn(norm_raw)
    best_tag: str | None = None
    best_sim = -1.0
    for cand in allowed:
        c_vec = vec_fn(cand)
        na = float(np.linalg.norm(q_vec))
        nb = float(np.linalg.norm(c_vec))
        sim = float(np.dot(q_vec, c_vec) / (na * nb)) if (na > 1e-8 and nb > 1e-8) else 0.0
        if sim > best_sim:
            best_sim = sim
            best_tag = cand

    if best_tag is not None and best_sim >= min_similarity:
        return best_tag, True
    return None, False


def enforce_taxonomy(
    tags: VideoMetadataTags,
    taxonomy: dict[str, list[str]],
    *,
    embed_fn: TextEmbedFn | None = None,
) -> VideoMetadataTags:
    """Filter/map every tag field in ``tags`` to its controlled taxonomy vocabulary."""
    remapped: dict[str, str] = dict(tags.mapped_out_of_vocab)

    def _clean_list(values: Sequence[str], key: str, default: list[str]) -> list[str]:
        allowed = taxonomy.get(key, [])
        kept: list[str] = []
        for v in values:
            mapped, was_mapped = map_tag_to_vocabulary(v, allowed, embed_fn=embed_fn)
            if mapped is not None:
                if was_mapped:
                    remapped[v] = mapped
                if mapped not in kept:
                    kept.append(mapped)
            else:
                remapped[v] = "REJECTED"
        return kept or default

    return VideoMetadataTags(
        genres=_clean_list(tags.genres, "genres", ["highlight_reel"]),
        moods=_clean_list(tags.moods, "moods", ["neutral"]),
        themes=_clean_list(tags.themes, "themes", ["live_broadcast"]),
        content_advisory=_clean_list(tags.content_advisory, "content_advisories", ["none"]),
        languages=_clean_list(tags.languages, "languages", ["en"]),
        entities=tags.entities,
        keywords=list(dict.fromkeys(k.strip().lower() for k in tags.keywords if k.strip()))[:12],
        mapped_out_of_vocab=remapped,
    )


def _heuristic_tags(
    synopsis_en: str,
    descriptions: Sequence[ShotDescription],
    transcript: Sequence[TranscriptSegment],
) -> VideoMetadataTags:
    blob = (
        synopsis_en
        + " "
        + " ".join(d.description + " " + d.event + " " + d.setting for d in descriptions)
        + " "
        + " ".join(s.text for s in transcript)
    ).lower()

    genres: list[str] = []
    if any(k in blob for k in ("cricket", "wicket", "goal", "match", "stadium", "six")):
        genres.append("sports")
    if any(k in blob for k in ("news", "headline", "breaking", "studio")):
        genres.append("news")
    if any(k in blob for k in ("interview", "talk", "guest")):
        genres.append("talk_show")
    if not genres:
        genres.append("highlight_reel")

    moods = sorted({d.mood for d in descriptions if d.mood}) or ["neutral"]
    themes: list[str] = []
    if "celebration" in blob or "six" in blob or "goal" in blob:
        themes.append("celebration")
    if "interview" in blob:
        themes.append("interview")
    if not themes:
        themes.append("live_broadcast")

    langs = sorted({s.lang for s in transcript if s.lang}) or ["en"]
    flags = sorted({f for d in descriptions for f in d.safety_flags if f}) or ["none"]
    if len(flags) > 1 and "none" in flags:
        flags = [f for f in flags if f != "none"]

    keywords = sorted(
        {obj for d in descriptions for obj in d.objects if obj}
        | {d.event for d in descriptions if d.event != "none"}
    )[:10]

    return VideoMetadataTags(
        genres=genres,
        moods=moods,
        themes=themes,
        content_advisory=flags,
        languages=langs,
        entities=EntityTags(),
        keywords=keywords,
    )


def tag_video(
    synopsis_en: str,
    descriptions: Sequence[ShotDescription],
    *,
    transcript: Sequence[TranscriptSegment] = (),
    client: VLMClient | None = None,
    taxonomy_path: str | Path | None = None,
    allow_fallback: bool = True,
    embed_fn: TextEmbedFn | None = None,
) -> VideoMetadataTags:
    """Generate controlled-vocabulary OTT metadata tags for a video."""
    vlm = client or VLMClient()
    taxonomy = load_taxonomy(taxonomy_path)
    prompt = build_tagging_prompt(
        synopsis_en,
        [d.description for d in descriptions],
        taxonomy,
    )
    raw_tags = vlm.complete_json(
        prompt,
        VideoMetadataTags,
        fallback_fn=(
            (lambda: _heuristic_tags(synopsis_en, descriptions, transcript))
            if allow_fallback
            else None
        ),
    )
    return enforce_taxonomy(raw_tags, taxonomy, embed_fn=embed_fn)
