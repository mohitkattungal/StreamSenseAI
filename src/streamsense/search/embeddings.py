"""Multimodal shot embeddings (OpenCLIP, CLAP/MFCC-Mel, sentence-transformers) and pHash.

Why this design:
    * Video retrieval queries arrive across different modalities: visual ("crowd at night"),
      semantic/dialogue ("post-match interview"), and acoustic ("stadium cheering").
    * Separating visual (OpenCLIP ViT-B-32), text (MiniLM), and audio (CLAP or fast
      MFCC+log-mel statistics) into L2-normalised embeddings allows late-fusion weighting
      and independent modality ablation without rebuilding the whole index.
    * Perceptual hashing (64-bit DCT pHash) complements audio fingerprinting (Module 4)
      to catch re-encoded or cropped video re-uploads.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import librosa
import numpy as np
import torch
from PIL import Image

from streamsense.config import REPO_ROOT

log = logging.getLogger(__name__)

AudioEmbedBackend = Literal["mfcc_mel", "clap"]


def _patch_windows_safetensors_pread() -> None:
    """Avoid Windows mmap access violations (e.g. OneDrive paths) by using ``pread``."""
    if os.name != "nt":
        return
    try:
        import safetensors
        import safetensors.torch as st
    except ImportError:
        return

    if not getattr(st.load_file, "_streamsense_pread_patched", False):
        orig_load_file = st.load_file
        if "backend" in inspect.signature(orig_load_file).parameters:

            @functools.wraps(orig_load_file)
            def _load_file_pread(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
                kwargs.setdefault("backend", "pread")
                return orig_load_file(*args, **kwargs)

            _load_file_pread._streamsense_pread_patched = True  # type: ignore[attr-defined]
            st.load_file = _load_file_pread

    if not getattr(safetensors.safe_open, "_streamsense_pread_patched", False):
        orig_safe_open = safetensors.safe_open
        if "backend" in inspect.signature(orig_safe_open).parameters:

            @functools.wraps(orig_safe_open)
            def _safe_open_pread(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("backend", "pread")
                return orig_safe_open(*args, **kwargs)

            _safe_open_pread._streamsense_pread_patched = True  # type: ignore[attr-defined]
            safetensors.safe_open = _safe_open_pread  # type: ignore[misc, assignment]


def ensure_search_cache_env() -> None:
    """Direct HuggingFace, Torch, and OpenCLIP caches into ``.cache/``."""
    cache_root = REPO_ROOT / ".cache"
    hf_dir = cache_root / "huggingface"
    torch_dir = cache_root / "torch"
    hf_dir.mkdir(parents=True, exist_ok=True)
    torch_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_dir))
    os.environ.setdefault("TORCH_HOME", str(torch_dir))
    _patch_windows_safetensors_pread()


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalised float32 1D vector (safe for zero vectors)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).astype(np.float32) if norm > 1e-8 else arr


@functools.lru_cache(maxsize=2)
def _load_openclip(model_name: str, pretrained: str, device: str) -> tuple[Any, Any, Any]:
    ensure_search_cache_env()
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


@functools.lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str, device: str) -> Any:
    ensure_search_cache_env()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


@functools.lru_cache(maxsize=1)
def _load_clap(model_id: str) -> tuple[Any, Any]:
    ensure_search_cache_env()
    from transformers import ClapModel, ClapProcessor

    proc = ClapProcessor.from_pretrained(model_id)
    model = ClapModel.from_pretrained(model_id)
    model.eval()
    return proc, model


class VisualEmbedder:
    """OpenCLIP visual & text-to-image encoder (``ViT-B-32`` by default)."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )

    def embed_image(self, image_path: str | Path) -> np.ndarray:
        """Encode a keyframe image into an L2-normalised 512-d OpenCLIP vector."""
        model, preprocess, _ = _load_openclip(self.model_name, self.pretrained, self.device)
        with Image.open(Path(image_path)) as im:
            img_t = preprocess(im.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = model.encode_image(img_t)[0].cpu().numpy()
        return l2_normalize(feat)

    def embed_text(self, query: str) -> np.ndarray:
        """Encode a text query into the shared OpenCLIP image-text embedding space."""
        model, _, tokenizer = _load_openclip(self.model_name, self.pretrained, self.device)
        tokens = tokenizer([query]).to(self.device)
        with torch.no_grad():
            feat = model.encode_text(tokens)[0].cpu().numpy()
        return l2_normalize(feat)


class TextEmbedder:
    """Semantic text encoder via ``sentence-transformers`` (``all-MiniLM-L6-v2``)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )

    def embed(self, text: str) -> np.ndarray:
        """Encode text into an L2-normalised semantic vector."""
        model = _load_sentence_transformer(self.model_name, self.device)
        vec = model.encode(text or " ", normalize_embeddings=True)
        return l2_normalize(np.asarray(vec, dtype=np.float32))


def embed_audio_mfcc_mel(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Fast 120-d acoustic embedding: 20 MFCC (mean+std) + 40 log-mel (mean+std)."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size < 512:
        return np.zeros(120, dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=20)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=40), ref=np.max)
    vec = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(mel, axis=1),
            np.std(mel, axis=1),
        ]
    )
    return l2_normalize(vec)


def embed_audio(
    audio: np.ndarray,
    sr: int = 16000,
    *,
    backend: AudioEmbedBackend = "mfcc_mel",
) -> np.ndarray:
    """Encode an audio clip via CLAP (when selected & available) or MFCC/log-mel stats."""
    if backend == "clap":
        try:
            proc, model = _load_clap("laion/clap-htsat-unfused")
            mono = np.asarray(audio, dtype=np.float32).reshape(-1)
            if sr != 48000:
                mono = librosa.resample(mono, orig_sr=sr, target_sr=48000)
            inputs = proc(audios=mono, sampling_rate=48000, return_tensors="pt")
            with torch.no_grad():
                feat = model.get_audio_features(**inputs)[0].cpu().numpy()
            return l2_normalize(feat)
        except Exception as exc:
            log.warning("CLAP embedding failed (%s); falling back to mfcc_mel", exc)
    return embed_audio_mfcc_mel(audio, sr=sr)


def compute_phash(image_path: str | Path, *, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual hash (DCT pHash) as a 16-char hexadecimal string."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image for pHash: {image_path}")
    resized = cv2.resize(img, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(resized.astype(np.float32))
    low_freq = dct[:hash_size, :hash_size]
    # Exclude DC coefficient [0, 0] when taking median so brightness shifts don't skew bits
    med = float(np.median(low_freq.flatten()[1:]))
    bits = (low_freq > med).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    hex_len = (hash_size * hash_size) // 4
    return f"{val:0{hex_len}x}"


def phash_similarity(hex_a: str, hex_b: str) -> float:
    """Return normalised Hamming similarity in ``[0.0, 1.0]`` between two hex pHashes."""
    if not hex_a or not hex_b:
        return 0.0
    n_bits = min(len(hex_a), len(hex_b)) * 4
    if n_bits <= 0:
        return 0.0
    xor_val = int(hex_a, 16) ^ int(hex_b, 16)
    dist = xor_val.bit_count()
    return round(1.0 - (dist / float(n_bits)), 4)


def aggregate_video_embedding(shot_vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Aggregate shot vectors into a single video vector via L2-normalised mean + max pooling."""
    if not shot_vectors:
        return np.zeros(0, dtype=np.float32)
    mat = np.vstack([l2_normalize(v) for v in shot_vectors])
    mean_pool = np.mean(mat, axis=0)
    max_pool = np.max(mat, axis=0)
    return l2_normalize(np.concatenate([mean_pool, max_pool]))
