"""LLM-as-judge: evaluación de restricciones blandas en [0,1]."""
from __future__ import annotations

import json
import logging
import re

from llm.client import LLMClient
from llm.prompts import judge_prompt
from src.problem import Instance

log = logging.getLogger(__name__)

_KEYS = ("tone", "intent", "coherence", "naturalness")


def _extract_json(raw: str) -> dict[str, float] | None:
    """Extrae el primer objeto JSON válido del texto."""
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        d = json.loads(match.group(0))
        return {k: float(d.get(k, 0.0)) for k in _KEYS}
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def evaluate_soft(text: str, inst: Instance, judge: LLMClient) -> dict[str, float]:
    """Devuelve un dict con puntuaciones en [0,1] para los criterios blandos.

    Si el LLM devuelve algo no parseable, todos los criterios valen 0.
    """
    if not text.strip():
        return {k: 0.0 for k in _KEYS}

    raw = judge.ask(judge_prompt(text, inst), temperature=0.0)
    parsed = _extract_json(raw)
    if parsed is None:
        log.warning("Judge returned non-JSON response: %r", raw[:200])
        return {k: 0.0 for k in _KEYS}

    return {k: max(0.0, min(1.0, parsed[k])) for k in _KEYS}


def utility(soft_scores: dict[str, float], weights: dict[str, float]) -> float:
    """U = sum_j w_j * s_j  (siempre que C_h se cumpla, lo gestiona el caller)."""
    return sum(weights.get(k, 0.0) * v for k, v in soft_scores.items())
