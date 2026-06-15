"""Operadores de reparación dirigida por LLM.

Toma un texto que viola C_h y produce uno corregido manteniendo lo máximo posible
del original. Esta es la "búsqueda local" del CSP en el espacio textual.
"""
from __future__ import annotations

import logging

from llm.client import LLMClient
from llm.prompts import repair_prompt
from src.problem import Instance
from validation.hard import validate_hard

log = logging.getLogger(__name__)


def repair(
    text: str,
    violations: list[str],
    inst: Instance,
    llm: LLMClient,
    max_attempts: int = 2,
) -> tuple[str, bool]:
    """Intenta reparar `text`. Devuelve (texto_final, ok)."""
    current = text
    current_violations = violations

    for attempt in range(max_attempts):
        if not current_violations:
            return current, True
        prompt = repair_prompt(current, current_violations, inst)
        repaired = llm.ask(prompt, temperature=0.3).strip()
        # quedarse con la primera línea no vacía (el LLM puede excederse)
        for line in repaired.splitlines():
            if line.strip():
                repaired = line.strip()
                break

        ok, new_violations = validate_hard(repaired, inst.hard)
        log.debug(
            "Repair attempt %d/%d: ok=%s, violations=%s",
            attempt + 1, max_attempts, ok, new_violations,
        )
        current = repaired
        current_violations = new_violations
        if ok:
            return current, True

    return current, False
