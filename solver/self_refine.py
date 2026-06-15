"""Self-Refine: bucle Generate → Validate → Refine sobre un único candidato.

Equivalente a Beam con k=1 pero con crítica explícita basada en los scores blandos
peores y reparación dirigida ante violaciones duras.
"""
from __future__ import annotations

import logging

from llm.prompts import gen_prompt, refine_prompt
from src.problem import Instance, Solution

from .base import Solver
from .repair import repair

log = logging.getLogger(__name__)


class SelfRefineSolver(Solver):
    def __init__(
        self,
        gen_llm,
        judge_llm,
        max_iter: int = 5,
        threshold: float = 0.85,
        repair_attempts: int = 2,
        **_,
    ):
        super().__init__(gen_llm, judge_llm)
        self.T = max_iter
        self.threshold = threshold
        self.repair_attempts = repair_attempts

    def _gen_one(self, inst: Instance) -> str:
        raw = self.gen.ask(gen_prompt(inst, 1), temperature=0.9)
        for line in raw.splitlines():
            if line.strip():
                return line.strip(" -•").strip()
        return raw.strip()

    def solve(self, inst: Instance) -> Solution:
        text = self._gen_one(inst)
        best = Solution(text="", hard_ok=False)

        for t in range(self.T):
            sol = self.score_candidate(text, inst)
            if not sol.hard_ok and self.repair_attempts > 0:
                text, ok = repair(text, sol.violations, inst, self.gen, self.repair_attempts)
                if ok:
                    sol = self.score_candidate(text, inst)
            sol.iterations = t + 1

            if sol.hard_ok and sol.utility > best.utility:
                best = sol
            log.debug("SelfRefine iter %d/%d utility=%.3f", t + 1, self.T, sol.utility)

            if best.hard_ok and best.utility >= self.threshold:
                return best

            # Refinamiento dirigido por el criterio más débil
            if sol.hard_ok:
                text = self.gen.ask(
                    refine_prompt(text, sol.soft_scores, inst), temperature=0.5
                ).strip()
                # primera línea no vacía
                for line in text.splitlines():
                    if line.strip():
                        text = line.strip()
                        break

        if not best.text:
            best = sol
        return best
