"""Baselines simples para comparación experimental.

- NaiveSolver(n_initial=1): zero-shot puro, sin loop.
- NaiveSolver(n_initial=N): generate-and-test (genera N, devuelve el primero válido).
"""
from __future__ import annotations

from llm.prompts import gen_prompt
from src.problem import Instance, Solution

from .base import Solver


class NaiveSolver(Solver):
    def __init__(self, gen_llm, judge_llm, n_initial: int = 1, **_):
        super().__init__(gen_llm, judge_llm)
        self.n_initial = n_initial

    def _generate(self, inst: Instance, n: int) -> list[str]:
        raw = self.gen.ask(gen_prompt(inst, n), temperature=0.9)
        cands = [ln.strip(" -•").strip() for ln in raw.splitlines() if ln.strip()]
        return cands[:n] if cands else [raw.strip()]

    def solve(self, inst: Instance) -> Solution:
        best = Solution(text="", hard_ok=False)
        for cand in self._generate(inst, self.n_initial):
            sol = self.score_candidate(cand, inst)
            sol.iterations = 1
            if sol.hard_ok and sol.utility > best.utility:
                best = sol
            elif not best.text:
                best = sol  # mejor candidato hasta ahora aunque falle dura
        return best
