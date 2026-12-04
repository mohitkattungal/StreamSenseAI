"""Unified VLM/LLM adapter with Gemini -> Groq fallback, retries, caching, and JSON validation.

Why this design:
    * Hard Rule 8 mandates a single adapter handling retries, timeouts, Pydantic JSON
      validation, and provider fallback (free-tier Gemini vision -> Groq) so no module
      directly couples to a vendor SDK.
    * On-disk SHA-256 response caching in ``.cache/vlm/`` eliminates duplicate API spend
      and latency across re-runs and evaluation iterations.
    * Token/cost accounting + JSON-validity metrics are recorded per call so ``eval_vlm_tags``
      can report exact latency, cache hit rate, and estimated cost per minute of video.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from streamsense.config import REPO_ROOT, Secrets
from streamsense.vlm.prompts import SYSTEM_GUARDRAIL

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Default free-tier capable models for Gemini & Groq
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GROQ_TEXT_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_VISION_MODEL = "openai/gpt-oss-120b"

# Indicative USD per 1M tokens (free tiers cost $0 on quota; tracked for paid-tier estimation)
_COST_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "qwen/qwen3.8-27b": (0.15, 0.60),
}


class VLMError(RuntimeError):
    """Base error raised by :class:`VLMClient`."""


class VLMProviderError(VLMError):
    """Raised when all configured providers fail or no API keys are available."""


class VLMResponseError(VLMError):
    """Raised when a model response fails JSON extraction or Pydantic schema validation."""


class _TransientProviderError(RuntimeError):
    """Internal retryable provider failure (rate-limit / timeout / 5xx)."""


@dataclass
class VLMUsageStats:
    """Cumulative telemetry tracked across :class:`VLMClient` calls."""

    total_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    json_valid_calls: int = 0
    json_failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    provider_counts: dict[str, int] = field(default_factory=dict)

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return round(self.cache_hits / float(total), 4) if total > 0 else 0.0

    @property
    def json_validity_rate(self) -> float:
        total = self.json_valid_calls + self.json_failed_calls
        return round(self.json_valid_calls / float(total), 4) if total > 0 else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return (
            round(self.total_latency_ms / float(self.cache_misses), 2) if self.cache_misses else 0.0
        )


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    # Extract outermost JSON object or array if stray prose surrounds it
    obj_match = re.search(r"(\{.*\}|\[.*\])", txt, re.DOTALL)
    return obj_match.group(1) if obj_match else txt


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class VLMClient:
    """Unified VLM/LLM adapter supporting Gemini -> Groq fallback, disk cache, and schemas."""

    def __init__(
        self,
        *,
        providers: Sequence[str] = ("gemini", "groq"),
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        groq_text_model: str = DEFAULT_GROQ_TEXT_MODEL,
        groq_vision_model: str = DEFAULT_GROQ_VISION_MODEL,
        temperature: float = 0.2,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        cache_dir: str | Path | None = None,
        secrets: Secrets | None = None,
    ) -> None:
        self.providers = list(providers)
        self.gemini_model = gemini_model
        self.groq_text_model = groq_text_model
        self.groq_vision_model = groq_vision_model
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir) if cache_dir else (REPO_ROOT / ".cache" / "vlm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.secrets = secrets or Secrets()
        self.stats = VLMUsageStats()

    def _cache_key(
        self,
        prompt: str,
        image_paths: Sequence[Path],
        schema_name: str,
    ) -> str:
        img_hashes: list[str] = []
        for p in image_paths:
            if p.exists():
                img_hashes.append(_hash_bytes(p.read_bytes()))
            else:
                img_hashes.append(str(p))
        blob = json.dumps(
            {
                "providers": self.providers,
                "gemini_model": self.gemini_model,
                "groq_text": self.groq_text_model,
                "groq_vision": self.groq_vision_model,
                "temperature": self.temperature,
                "schema": schema_name,
                "prompt": prompt,
                "images": img_hashes,
            },
            sort_keys=True,
        ).encode("utf-8")
        return _hash_bytes(blob)

    def _read_cache(self, key: str) -> str | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return str(payload["raw_text"])
        except Exception:
            return None

    def _write_cache(self, key: str, raw_text: str, provider: str) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(
            json.dumps({"provider": provider, "raw_text": raw_text}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _record_usage(self, provider: str, model: str, in_tok: int, out_tok: int) -> None:
        self.stats.prompt_tokens += in_tok
        self.stats.completion_tokens += out_tok
        self.stats.provider_counts[provider] = self.stats.provider_counts.get(provider, 0) + 1
        in_rate, out_rate = _COST_PER_1M_USD.get(model, (0.15, 0.60))
        self.stats.estimated_cost_usd += (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0

    def _call_gemini(
        self, prompt: str, image_paths: Sequence[Path], *, json_mode: bool = True
    ) -> str:
        if not self.secrets.gemini_api_key:
            raise VLMProviderError("GEMINI_API_KEY not configured")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.secrets.gemini_api_key)
        contents: list[Any] = [prompt]
        for img_p in image_paths:
            mime = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
            contents.append(types.Part.from_bytes(data=img_p.read_bytes(), mime_type=mime))

        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_GUARDRAIL,
            temperature=self.temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        try:
            resp = client.models.generate_content(
                model=self.gemini_model,
                contents=contents,
                config=cfg,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "rate", "quota", "timeout", "503", "500")):
                raise _TransientProviderError(str(exc)) from exc
            raise VLMProviderError(f"Gemini call failed: {exc}") from exc

        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        self._record_usage("gemini", self.gemini_model, in_tok, out_tok)
        return str(getattr(resp, "text", "") or "")

    def _call_groq(self, prompt: str, image_paths: Sequence[Path]) -> str:
        if not self.secrets.groq_api_key:
            raise VLMProviderError("GROQ_API_KEY not configured")
        from groq import Groq

        client = Groq(api_key=self.secrets.groq_api_key, timeout=self.timeout_s)
        model = self.groq_vision_model if image_paths else self.groq_text_model

        user_content: Any
        if image_paths:
            parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img_p in image_paths:
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                mime = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
                parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                )
            user_content = parts
        else:
            user_content = prompt

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_GUARDRAIL},
                    {"role": "user", "content": user_content},
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            # Retry text-only if Groq fallback model rejects image_url parts.
            if image_paths and "image" in str(exc).lower():
                try:
                    resp = client.chat.completions.create(
                        model=self.groq_text_model,
                        messages=[
                            {"role": "system", "content": SYSTEM_GUARDRAIL},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=self.temperature,
                        response_format={"type": "json_object"},
                    )
                    model = self.groq_text_model
                except Exception as inner_exc:
                    raise VLMProviderError(f"Groq call failed: {inner_exc}") from inner_exc
            else:
                msg = str(exc).lower()
                if any(k in msg for k in ("429", "rate", "timeout", "503", "500")):
                    raise _TransientProviderError(str(exc)) from exc
                raise VLMProviderError(f"Groq call failed: {exc}") from exc

        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        self._record_usage("groq", model, in_tok, out_tok)
        return str(resp.choices[0].message.content or "")

    def _invoke_provider_with_retry(
        self,
        provider: str,
        prompt: str,
        image_paths: Sequence[Path],
    ) -> str:
        @retry(
            reraise=True,
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
            retry=retry_if_exception_type(_TransientProviderError),
        )
        def _do() -> str:
            if provider == "gemini":
                return self._call_gemini(prompt, image_paths, json_mode=True)
            if provider == "groq":
                return self._call_groq(prompt, image_paths)
            raise VLMProviderError(f"Unknown VLM provider: {provider!r}")

        return _do()

    def complete_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        images: Sequence[str | Path] = (),
        use_cache: bool = True,
        fallback_fn: Callable[[], T] | None = None,
    ) -> T:
        """Query providers with fallback, disk cache, and strict Pydantic validation."""
        self.stats.total_calls += 1
        img_paths = [Path(p) for p in images]
        key = self._cache_key(prompt, img_paths, schema.__name__)

        if use_cache:
            cached = self._read_cache(key)
            if cached is not None:
                try:
                    parsed = schema.model_validate_json(_strip_json_fences(cached))
                    self.stats.cache_hits += 1
                    self.stats.json_valid_calls += 1
                    return parsed
                except ValidationError:
                    pass

        self.stats.cache_misses += 1
        t0 = time.perf_counter()
        last_err: Exception | None = None

        for provider in self.providers:
            try:
                raw_text = self._invoke_provider_with_retry(provider, prompt, img_paths)
                cleaned = _strip_json_fences(raw_text)
                validated = schema.model_validate_json(cleaned)
                self.stats.json_valid_calls += 1
                self.stats.total_latency_ms += (time.perf_counter() - t0) * 1000.0
                if use_cache:
                    self._write_cache(key, cleaned, provider)
                return validated
            except (ValidationError, json.JSONDecodeError) as exc:
                self.stats.json_failed_calls += 1
                last_err = VLMResponseError(
                    f"{provider} returned invalid JSON for {schema.__name__}: {exc}"
                )
                log.warning("VLM schema validation error (%s): %s", provider, exc)
            except Exception as exc:
                last_err = exc
                log.warning("VLM provider %s failed: %s", provider, exc)

        self.stats.total_latency_ms += (time.perf_counter() - t0) * 1000.0
        if fallback_fn is not None:
            log.info(
                "Using local heuristic fallback for %s (providers unavailable)", schema.__name__
            )
            result = fallback_fn()
            self.stats.json_valid_calls += 1
            self.stats.provider_counts["heuristic_fallback"] = (
                self.stats.provider_counts.get("heuristic_fallback", 0) + 1
            )
            return result

        if isinstance(last_err, VLMResponseError):
            raise last_err
        raise VLMProviderError(f"All VLM providers failed ({self.providers}): {last_err}")
