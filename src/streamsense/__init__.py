"""StreamSense AI: multilingual audio-video intelligence pipeline for OTT content."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"

_CACHE_ROOT = Path(__file__).resolve().parents[2] / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE_ROOT / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_ROOT / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE_ROOT / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
