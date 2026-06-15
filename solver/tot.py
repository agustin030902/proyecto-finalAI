"""Tree of Thoughts: árbol de profundidad d con factor de ramificación b.

En cada nivel se evalúan todos los nodos y se queda con los top-k para expandir.
Más caro que Beam pero suele converger en menos pasos a soluciones de alta utilidad.
"""
from __future__ import annotations

import heapq
import logging

from llm.prompts import gen_prompt, tot_expand_prompt
from src.problem import Instance, Solution

from .base import Solver
from .repair import repair

log = logging.getLogger(__name__)


class ToTSolver(Solver):
    def __init__(
        self,
        gen_llm,
        judge_llm,
        branching: int = 3,
        depth: int = 3,
        keep_top: int = 3,
        threshold: float = 0.85,
        repair_attempts: int = 2,
        **_,
    ):
        super().__init__(gen_llm, judge_llm)
        self.b = branching
        self.d = depth
        self.keep_top = keep_top
        self.threshold = threshold
        self.repair_attempts = repair_attempts

    def _gen_root(self, inst: Instance, n: int) -> list[str]:
        raw = self.gen.ask(gen_prompt(inst, n), temperature=0.9)
        return [ln.strip(" -•").strip() for ln in raw.splitlines() if ln.strip()][:n]

    def _expand(self, text: str, inst: Instance) -> list[str]:
        raw = self.gen.ask(tot_expand_prompt(text, self.b, inst), temperature=0.85)
        return [ln.strip(" -•").strip() for ln in raw.splitlines() if ln.strip()][: self.b]

    def _eval(self, text: str, inst: Instance, depth: int) -> Solution:
        sol = self.score_candidate(text, inst)
        if not sol.hard_ok and self.repair_attempts > 0:
            repaired, ok = repair(text, sol.violations, inst, self.gen, self.repair_attempts)
            if ok:
                sol = self.score_candidate(repaired, inst)
        sol.iterations = depth + 1
        return sol

    def solve(self, inst: Instance) -> Solution:
        roots = self._gen_root(inst, self.b)
        frontier = [self._eval(r, inst, 0) for r in roots]
        best = max(
            (s for s in frontier if s.hard_ok),
            key=lambda s: s.utility,
            default=Solution(text="", hard_ok=False),
        )

        for d in range(1, self.d):
            # Quedarse con los k mejores nodos válidos para expandir
            valid = [s for s in frontier if s.hard_ok] or frontier
            top = heapq.nlargest(self.keep_top, valid, key=lambda s: s.utility)
            log.debug("ToT depth=%d, kept %d nodes", d, len(top))

            if best.hard_ok and best.utility >= self.threshold:
                return best

            new_frontier: list[Solution] = []
            for node in top:
                for child_text in self._expand(node.text, inst):
                    child = self._eval(child_text, inst, d)
                    new_frontier.append(child)
                    if child.hard_ok and child.utility > best.utility:
                        best = child
            frontier = new_frontier

        return best
