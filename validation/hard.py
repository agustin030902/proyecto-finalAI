"""Validadores deterministas para restricciones duras.

Son rápidos (O(|M|)) y no requieren LLM. Se ejecutan siempre antes que el judge.
"""
from __future__ import annotations

import re

from src.problem import HardConstraint


def _contains_word(text: str, word: str) -> bool:
    """Match de palabra completa, insensible a mayúsculas y acentos parciales."""
    pattern = r"\b" + re.escape(word.lower()) + r"\b"
    return re.search(pattern, text.lower()) is not None


def validate_hard(text: str, c: HardConstraint) -> tuple[bool, list[str]]:
    """Devuelve (ok, lista_de_violaciones) — usadas luego por el repair operator."""
    violations: list[str] = []
    n = len(text)

    if n < c.min_len:
        violations.append(f"too_short:{n}<{c.min_len}")
    if n > c.max_len:
        violations.append(f"too_long:{n}>{c.max_len}")

    for w in c.required_words:
        if not _contains_word(text, w):
            violations.append(f"missing_required:{w}")

    for w in c.forbidden_words:
        if _contains_word(text, w):
            violations.append(f"contains_forbidden:{w}")

    return (len(violations) == 0, violations)


def violation_summary(violations: list[str]) -> str:
    """Resumen legible para el repair prompt."""
    if not violations:
        return "(sin violaciones)"
    return "; ".join(violations)
