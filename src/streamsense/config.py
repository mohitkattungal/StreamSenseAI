"""Configuration loader: YAML (behaviour) + environment (secrets).

Why this design:
    * Behaviour knobs live in versioned YAML so experiments are reproducible and diffable.
    * Secrets live only in the environment / .env (never in YAML, never committed).
    * Pydantic validates both at start-up, so a typo fails fast instead of mid-pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
LANGUAGES_CONFIG = REPO_ROOT / "configs" / "languages.yaml"


class _Strict(BaseModel):
    """Base model that rejects unknown keys (catches YAML typos)."""

    model_config = ConfigDict(extra="forbid")


class PathsCfg(_Strict):
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    cache_dir: Path = Path(".cache")


class VideoCfg(_Strict):
    target_fps: int = Field(25, gt=0)
    proxy_height: int = Field(480, gt=0)
    shot_detector: Literal["content", "adaptive", "histogram"] = "content"
    shot_threshold: float = Field(27.0, gt=0)
    min_shot_len_s: float = Field(1.0, ge=0)
    vertical_aspect: tuple[int, int] = (9, 16)


class AudioCfg(_Strict):
    sample_rate: int = 16000
    broadcast_sample_rate: int = 48000
    target_lufs: float = -23.0
    separation_model: str = "htdemucs"
    enhance_backend: Literal["noisereduce", "deepfilternet"] = "noisereduce"


class VisionCfg(_Strict):
    detector_weights: str = "yolov8n.pt"
    finetuned_weights: str = "models/yolo_finetuned.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = Field(0.35, ge=0, le=1)
    iou: float = Field(0.5, ge=0, le=1)
    frame_stride: int = Field(3, ge=1)


class SpeechCfg(_Strict):
    asr_model: Literal["tiny", "base", "small", "medium"] = "small"
    asr_compute_type: str = "int8"
    languages: list[str] = ["en", "hi", "mr"]
    tts_voices: dict[str, str] = {}
    diarization_backend: Literal["pyannote", "speechbrain", "energy_fallback"] = "pyannote"


class VlmCfg(_Strict):
    providers: list[str] = ["gemini", "groq"]
    keyframes_per_shot: int = Field(1, ge=1)
    max_shots_per_call: int = Field(8, ge=1)
    temperature: float = Field(0.2, ge=0, le=2)


class SearchCfg(_Strict):
    backend: Literal["qdrant", "faiss"] = "qdrant"
    frame_model: str = "ViT-B-32"
    top_k: int = Field(10, ge=1)


class HighlightsCfg(_Strict):
    weights: dict[str, float]
    target_duration_s: float = Field(45, gt=0)

    @field_validator("weights")
    @classmethod
    def _weights_sum_to_one(cls, v: dict[str, float]) -> dict[str, float]:
        if any(w < 0 for w in v.values()):
            raise ValueError("highlight weights must be non-negative")
        if abs(sum(v.values()) - 1.0) > 1e-6:
            raise ValueError(f"highlight weights must sum to 1.0, got {sum(v.values()):.4f}")
        return v


class AppConfig(_Strict):
    """Validated application config loaded from YAML."""

    paths: PathsCfg = PathsCfg()
    video: VideoCfg = VideoCfg()
    audio: AudioCfg = AudioCfg()
    vision: VisionCfg = VisionCfg()
    speech: SpeechCfg = SpeechCfg()
    vlm: VlmCfg = VlmCfg()
    search: SearchCfg = SearchCfg()
    highlights: HighlightsCfg

    @model_validator(mode="after")
    def _voices_cover_languages(self) -> AppConfig:
        missing = [lang for lang in self.speech.languages if lang not in self.speech.tts_voices]
        if missing:
            raise ValueError(f"speech.tts_voices missing entries for languages: {missing}")
        return self


class Secrets(BaseSettings):
    """API keys and tokens, read from environment or .env. Never logged."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    groq_api_key: str = ""
    hf_token: str = ""
    roboflow_api_key: str = ""
    streamsense_api_key: str = ""
    qdrant_url: str = "http://localhost:6333"


def load_config(path: str | os.PathLike[str] | None = None) -> AppConfig:
    """Load and validate a YAML config (defaults to ``configs/default.yaml``)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return AppConfig.model_validate(raw)


def load_languages(path: str | os.PathLike[str] | None = None) -> dict[str, dict[str, str]]:
    """Load the language registry (``configs/languages.yaml``)."""
    lang_path = Path(path) if path else LANGUAGES_CONFIG
    with lang_path.open("r", encoding="utf-8") as fh:
        data: dict[str, dict[str, str]] = yaml.safe_load(fh)
    return data
