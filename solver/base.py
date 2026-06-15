"""Solver abstracto y utilidades comunes."""
from __future__ import annotations

from abc import ABC, abstractmethod

from llm.client import LLMClient
from llm.judge import evaluate_soft, utility
from src.problem import Instance, Solution
from validation.hard import validate_hard


class Solver(ABC):
    """Interfaz común. Todos los solvers exponen .solve(Instance) -> Solution."""

    def __init__(self, gen_llm: LLMClient, judge_llm: LLMClient, **_: object) -> None:
        self.gen = gen_llm
        self.judge = judge_llm

    @abstractmethod
    def solve(self, inst: Instance) -> Solution:
        ...

    def score_candidate(self, text: str, inst: Instance) -> Solution:
        """Validación dura + evaluación blanda + utilidad. Núcleo compartido."""
        ok, violations = validate_hard(text, inst.hard)
        if not ok:
            return Solution(
                text=text, hard_ok=False, soft_scores={},
                utility=0.0, violations=violations,
            )
        soft = evaluate_soft(text, inst, self.judge)
        u = utility(soft, inst.soft.weights)
        return Solution(
            text=text, hard_ok=True, soft_scores=soft,
            utility=u, violations=[],
        )
