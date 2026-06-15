"""Modelo formal del CSP de generación de mensajes con restricciones.

Define el problema P = (X, D, C_h, C_s, f) descrito en la memoria.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class HardConstraint:
    """Restricciones duras: booleanas, se evalúan sin LLM."""
    min_len: int = 1
    max_len: int = 280
    required_words: list[str] = field(default_factory=list)
    forbidden_words: list[str] = field(default_factory=list)
    language: str = "es"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SoftConstraint:
    """Restricciones blandas: continuas en [0,1], evaluadas por LLM-as-judge."""
    tone: str = "neutral"
    intent: str = ""
    weights: dict[str, float] = field(default_factory=lambda: {
        "tone": 0.35,
        "intent": 0.35,
        "coherence": 0.15,
        "naturalness": 0.15,
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Instance:
    """Una instancia del problema."""
    id: str
    prompt: str
    hard: HardConstraint
    soft: SoftConstraint
    difficulty: str = "unknown"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Instance":
        return cls(
            id=d["id"],
            prompt=d["prompt"],
            hard=HardConstraint(**d["hard"]),
            soft=SoftConstraint(**d["soft"]),
            difficulty=d.get("difficulty", "unknown"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "difficulty": self.difficulty,
            "hard": self.hard.to_dict(),
            "soft": self.soft.to_dict(),
        }


@dataclass
class Solution:
    """Una solución candidata, anotada con sus puntuaciones."""
    text: str
    hard_ok: bool
    soft_scores: dict[str, float] = field(default_factory=dict)
    utility: float = 0.0
    violations: list[str] = field(default_factory=list)
    iterations: int = 0
    tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
