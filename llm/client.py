"""Cliente LLM agnóstico al proveedor con LiteLLM + caché en disco + reintentos.

Soporta cualquier modelo expuesto por LiteLLM. Ejemplos:
    lm_studio/llama-3.2-3b-instruct           (backend principal del proyecto)
    openai/llama-3.2-3b-instruct              (alias OpenAI-compatible, también vale para LM Studio)
    ollama/llama3.2:3b
    groq/llama-3.3-70b-versatile
    gemini/gemini-2.0-flash
    openrouter/meta-llama/llama-3.1-8b-instruct:free

LM Studio expone una API compatible con OpenAI en http://localhost:1234/v1 por defecto.
Este cliente lo detecta automáticamente cuando el modelo empieza por 'lm_studio/' o
cuando se pasa LMSTUDIO_HOST como variable de entorno.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from litellm import completion
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.cache import llm_cache

log = logging.getLogger(__name__)

# Endpoints por defecto de cada backend local
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_LMSTUDIO_HOST = "http://localhost:1234/v1"
LMSTUDIO_DUMMY_KEY = "lm-studio"  # LM Studio ignora la clave pero LiteLLM exige una


def _make_key(model: str, messages: list[dict], **kwargs: Any) -> str:
    """Clave de caché determinista a partir de model + messages + parámetros."""
    payload = {"model": model, "messages": messages, **kwargs}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_lmstudio(model: str) -> bool:
    return model.startswith("lm_studio/") or model.startswith("lmstudio/")


def _is_ollama(model: str) -> bool:
    return model.startswith("ollama/")


class LLMClient:
    """Wrapper unificado sobre LiteLLM.

    Args:
        model:         identificador del modelo en formato LiteLLM.
        temperature:   temperatura de sampling.
        use_cache:     cachear respuestas en disco para reproducibilidad.
        api_base:      URL base; se infiere automáticamente según el prefijo del modelo.
        max_tokens:    límite de tokens de respuesta.
        prompt_suffix: texto añadido al último mensaje de usuario en cada llamada.
                       Útil para soft-switches de modelos razonadores
                       (p.ej. " /no_think" desactiva el thinking de Qwen3).
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        use_cache: bool = True,
        api_base: str | None = None,
        max_tokens: int = 512,
        prompt_suffix: str = "",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.use_cache = use_cache
        self.max_tokens = max_tokens
        self.prompt_suffix = prompt_suffix
        self.api_base = api_base or self._infer_api_base(model)
        self._calls = 0
        self._cache_hits = 0

    @staticmethod
    def _infer_api_base(model: str) -> str | None:
        if _is_lmstudio(model):
            return os.getenv("LMSTUDIO_HOST", DEFAULT_LMSTUDIO_HOST)
        if _is_ollama(model):
            return os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        return None

    @property
    def stats(self) -> dict[str, int]:
        return {"calls": self._calls, "cache_hits": self._cache_hits}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _raw_call(self, messages: list[dict], **kwargs: Any) -> str:
        extra: dict[str, Any] = {"max_tokens": kwargs.pop("max_tokens", self.max_tokens)}
        if _is_ollama(self.model) and self.api_base:
            extra["api_base"] = self.api_base
        elif _is_lmstudio(self.model) and self.api_base:
            extra["api_base"] = self.api_base
            extra["api_key"] = LMSTUDIO_DUMMY_KEY
        resp = completion(
            model=self.model,
            messages=messages,
            temperature=kwargs.pop("temperature", self.temperature),
            **extra,
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    def chat(self, messages: list[dict], **kwargs: Any) -> str:
        self._calls += 1
        if self.prompt_suffix:
            messages = [dict(m) for m in messages]
            for m in reversed(messages):
                if m.get("role") == "user":
                    m["content"] = f"{m['content']}{self.prompt_suffix}"
                    break
        key = _make_key(
            self.model,
            messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        if self.use_cache and key in llm_cache:
            self._cache_hits += 1
            return llm_cache[key]

        text = self._raw_call(messages, **kwargs)

        if self.use_cache:
            llm_cache[key] = text
        return text

    def ask(self, prompt: str, **kwargs: Any) -> str:
        """Atajo para prompts de un solo turno."""
        return self.chat([{"role": "user", "content": prompt}], **kwargs)
