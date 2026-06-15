"""Beam Search con reparación dirigida y refinamiento (la propuesta principal).

Algoritmo:
  1. Generar k candidatos iniciales (Generate-and-test sembrado por LLM).
  2. Para cada candidato:
       - validar C_h. Si falla, intentar repair (búsqueda local LLM-guiada).
       - si C_h ok, puntuar con LLM-as-judge.
  3. Quedarse con top-k.
  4. Expandir variantes (ToT light) y volver a (2) hasta T_max o umbral.
"""
from __future__ import annotations

import logging

from llm.prompts import gen_prompt, tot_expand_prompt
from src.problem import Instance, Solution

from .base import Solver
from .repair import repair

log = logging.getLogger(__name__)


class BeamSolver(Solver):
    def __init__(
        self,
        gen_llm,
        judge_llm,
        beam_width: int = 4,
        max_iter: int = 5,
        threshold: float = 0.85,
        n_initial: int | None = None,
        repair_attempts: int = 2,
        **_,
    ):
        super().__init__(gen_llm, judge_llm)
        self.k = beam_width
        self.T = max_iter
        self.threshold = threshold
        self.n_initial = n_initial or beam_width
        self.repair_attempts = repair_attempts

    def _generate(self, inst: Instance, n: int) -> list[str]:
        raw = self.gen.ask(gen_prompt(inst, n), temperature=0.9)
        cands = [ln.strip(" -•").strip() for ln in raw.splitlines() if ln.strip()]
        return cands[:n]

    def _expand(self, text: str, inst: Instance, branching: int) -> list[str]:
        raw = self.gen.ask(tot_expand_prompt(text, branching, inst), temperature=0.85)
        return [ln.strip(" -•").strip() for ln in raw.splitlines() if ln.strip()][:branching]

    def solve(self, inst: Instance) -> Solution:
        log.debug("BeamSolver: k=%d, T=%d, threshold=%.2f", self.k, self.T, self.threshold)
        candidates = self._generate(inst, self.n_initial)
        best = Solution(text="", hard_ok=False)
        scored: list[Solution] = []  # garantiza definición si T == 0

        for t in range(self.T):
            scored = []
            for cand in candidates:
                sol = self.score_candidate(cand, inst)
                if not sol.hard_ok and self.repair_attempts > 0:
                    repaired, ok = repair(
                        cand, sol.violations, inst, self.gen, self.repair_attempts,
                    )
                    if ok:
                        sol = self.score_candidate(repaired, inst)
                sol.iterations = t + 1
                scored.append(sol)

            scored.sort(key=lambda s: (s.hard_ok, s.utility), reverse=True)

            if scored and scored[0].utility > best.utility and scored[0].hard_ok:
                best = scored[0]

            log.debug(
                "Iter %d/%d: best_utility=%.3f hard_ok=%s",
                t + 1, self.T, best.utility, best.hard_ok,
            )

            if best.hard_ok and best.utility >= self.threshold:
                return best

            # Beam: quedarse con los top-k mejores
            top = scored[: self.k]
            candidates = [s.text for s in top if s.text]

            # Expansión ToT-style: ramificar al mejor para mantener diversidad
            if top and t < self.T - 1:
                candidates += self._expand(top[0].text, inst, max(1, self.k // 2))

        if not best.text and scored:
            best = scored[0]
        return best
