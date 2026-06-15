"""Plantillas de prompts para generación, reparación, juicio y expansión ToT."""
from __future__ import annotations

from src.problem import Instance


def gen_prompt(inst: Instance, n: int) -> str:
    return f"""Eres un experto redactor en {inst.hard.language}. Genera {n} mensajes DIFERENTES
que cumplan ESTRICTAMENTE estas reglas.

Intención comunicativa: {inst.prompt}
Tono objetivo: {inst.soft.tone}
Intención fina: {inst.soft.intent}

REGLAS DURAS (obligatorias):
- Longitud entre {inst.hard.min_len} y {inst.hard.max_len} caracteres.
- DEBE incluir las palabras: {inst.hard.required_words or "(ninguna)"}
- NO puede incluir las palabras: {inst.hard.forbidden_words or "(ninguna)"}
- Idioma: {inst.hard.language}

FORMATO de salida:
- Un mensaje por línea.
- Sin numeración, sin viñetas, sin comillas, sin explicaciones.
- {n} líneas exactas."""


def repair_prompt(text: str, violations: list[str], inst: Instance) -> str:
    return f"""Tienes un mensaje que viola algunas restricciones. Corrígelo cambiando lo MÍNIMO posible.

Mensaje original:
<<<{text}>>>

Violaciones detectadas: {violations}

Reglas que el mensaje DEBE cumplir:
- Longitud entre {inst.hard.min_len} y {inst.hard.max_len} caracteres.
- Debe contener: {inst.hard.required_words or "(ninguna)"}
- No debe contener: {inst.hard.forbidden_words or "(ninguna)"}
- Tono: {inst.soft.tone}
- Idioma: {inst.hard.language}

Devuelve SOLO el mensaje corregido en una única línea, sin comillas ni explicaciones."""


def judge_prompt(text: str, inst: Instance) -> str:
    return f"""Eres un evaluador estricto de mensajes. Puntúa el siguiente mensaje
en una escala de 0.0 a 1.0 para cada criterio.

Mensaje:
<<<{text}>>>

Criterios:
- tone: ¿el tono coincide con "{inst.soft.tone}"? (0 = no coincide, 1 = perfecto)
- intent: ¿cumple la intención "{inst.soft.intent}"? (0 = no, 1 = sí)
- coherence: ¿es coherente y sin contradicciones? (0 = incoherente, 1 = perfectamente coherente)
- naturalness: ¿suena natural y fluido en {inst.hard.language}? (0 = robótico, 1 = natural)

Devuelve SOLO un JSON válido en una sola línea, sin texto adicional:
{{"tone": 0.0, "intent": 0.0, "coherence": 0.0, "naturalness": 0.0}}"""


def refine_prompt(text: str, soft_scores: dict[str, float], inst: Instance) -> str:
    weakest = min(soft_scores.items(), key=lambda kv: kv[1]) if soft_scores else ("tone", 0)
    return f"""Mejora el siguiente mensaje. Sigue cumpliendo TODAS las restricciones duras
y mejora especialmente el criterio "{weakest[0]}" (puntuación actual: {weakest[1]:.2f}).

Mensaje actual:
<<<{text}>>>

Reglas duras que deben seguir cumpliéndose:
- Longitud entre {inst.hard.min_len} y {inst.hard.max_len} caracteres.
- Debe contener: {inst.hard.required_words or "(ninguna)"}
- No debe contener: {inst.hard.forbidden_words or "(ninguna)"}
- Tono: {inst.soft.tone}

Devuelve SOLO el mensaje mejorado en una única línea."""


def tot_expand_prompt(text: str, branching: int, inst: Instance) -> str:
    return f"""Dada esta versión candidata, genera {branching} variantes DIVERSAS que
exploren formas distintas de cumplir las restricciones (cambia estructura, orden,
sinónimos, registros).

Versión actual:
<<<{text}>>>

Intención: {inst.prompt}
Tono: {inst.soft.tone}

Reglas duras (obligatorias):
- Longitud entre {inst.hard.min_len} y {inst.hard.max_len} caracteres.
- Debe contener: {inst.hard.required_words or "(ninguna)"}
- No debe contener: {inst.hard.forbidden_words or "(ninguna)"}

Devuelve {branching} líneas, una variante por línea, sin numerar ni explicar."""
