"""Simulated Annealing — el componente de SIMULACIÓN del proyecto.

Modela la generación de mensajes como un proceso termodinámico simulado:

  - Estado:        un mensaje M (string).
  - Energía:       E(M) = -U(M)  (queremos minimizar energía = maximizar utilidad).
  - Vecino:        M' = mutación textual del LLM (sinónimos, reordenar, parafrasear).
  - Temperatura:   T_t = T_0 · α^t   (cooling schedule geométrico).
  - Aceptación:    Criterio de Metropolis-Hastings:
                       si ΔE ≤ 0 → aceptar siempre,
                       si ΔE > 0 → aceptar con probabilidad exp(-ΔE / T_t).

Esto permite escapar de óptimos locales (a alta T se aceptan empeoramientos),
y converge a un óptimo a baja T. Es una técnica clásica de simulación estocástica
estudiada en cursos de IA y de Investigación Operativa.

Referencias clásicas: Kirkpatrick, Gelatt & Vecchi (1983), "Optimization by SA".
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass

from llm.prompts import gen_prompt, refine_prompt
from src.problem import Instance, Solution

from .base import Solver
from .repair import repair

log = logging.getLogger(__name__)


@dataclass
class SAHistory:
    """Trazas de la simulación, útiles para gráficos del informe."""
    temperatures: list[float]
    energies: list[float]
    accepted: list[bool]
    best_energy: list[float]


class SimulatedAnnealingSolver(Solver):
    """Simulated Annealing aplicado a generación de mensajes con restricciones.

    Args:
        t0:                temperatura inicial (alta → más exploración).
        alpha:             factor de enfriamiento geométrico (0<α<1, típico 0.85-0.95).
        max_iter:          nº máximo de transiciones.
        threshold_utility: si U(M) ≥ esto, terminar antes.
        seed:              semilla para reproducibilidad (¡crítico en simulación!).
        repair_attempts:   intentos de reparar candidatos que violan C_h.
    """

    def __init__(
        self,
        gen_llm,
        judge_llm,
        t0: float = 1.0,
        alpha: float = 0.9,
        max_iter: int = 20,
        threshold_utility: float = 0.9,
        seed: int = 42,
        repair_attempts: int = 2,
        hard_violation_penalty: float = 0.5,
        **_,
    ):
        super().__init__(gen_llm, judge_llm)
        self.t0 = t0
        self.alpha = alpha
        self.max_iter = max_iter
        self.threshold_utility = threshold_utility
        self.rng = random.Random(seed)
        self.repair_attempts = repair_attempts
        # Energía aplicada cuando C_h falla. Antes era 1.0 (rango total = 2 con T_0=1),
        # provocaba convergencia prematura. 0.5 mantiene el rango efectivo de ΔE en [-1, 1.5]
        # y permite que ocasionalmente se acepten estados infactibles al inicio (exploración).
        self.hard_violation_penalty = hard_violation_penalty
        self.history: SAHistory | None = None

    def _initial(self, inst: Instance) -> str:
        """Estado inicial: un candidato generado por el LLM."""
        raw = self.gen.ask(gen_prompt(inst, 1), temperature=0.9)
        for line in raw.splitlines():
            if line.strip():
                return line.strip(" -•").strip()
        return raw.strip()

    def _neighbor(self, current: Solution, inst: Instance) -> str:
        """Genera un vecino mediante refinamiento dirigido por el LLM."""
        scores = current.soft_scores or {
            "tone": 0.5, "intent": 0.5, "coherence": 0.5, "naturalness": 0.5,
        }
        # Variamos la temperatura del LLM con T para fomentar diversidad cuando T es alta
        llm_temp = min(1.0, 0.5 + 0.4 * self._current_t())
        raw = self.gen.ask(refine_prompt(current.text, scores, inst), temperature=llm_temp)
        for line in raw.splitlines():
            if line.strip():
                return line.strip(" -•").strip()
        return raw.strip() or current.text

    def _current_t(self) -> float:
        return getattr(self, "_t_now", self.t0)

    def _accept(self, delta_e: float, t: float) -> bool:
        """Criterio de Metropolis-Hastings."""
        if delta_e <= 0:
            return True
        if t <= 1e-9:
            return False
        return self.rng.random() < math.exp(-delta_e / t)

    def solve(self, inst: Instance) -> Solution:
        # Estado inicial
        text = self._initial(inst)
        current = self.score_candidate(text, inst)
        if not current.hard_ok and self.repair_attempts > 0:
            repaired, ok = repair(text, current.violations, inst, self.gen, self.repair_attempts)
            if ok:
                current = self.score_candidate(repaired, inst)

        best = current
        history = SAHistory(temperatures=[], energies=[], accepted=[], best_energy=[])

        t = self.t0
        for step in range(self.max_iter):
            self._t_now = t

            # Generar vecino
            neighbor_text = self._neighbor(current, inst)
            neighbor = self.score_candidate(neighbor_text, inst)
            if not neighbor.hard_ok and self.repair_attempts > 0:
                repaired, ok = repair(
                    neighbor_text, neighbor.violations, inst, self.gen, self.repair_attempts,
                )
                if ok:
                    neighbor = self.score_candidate(repaired, inst)

            # Energía: invertimos utilidad. Si C_h falla, aplicamos penalización
            # configurable. Con hard_violation_penalty=0.5 y T_0=1.0 el rango efectivo
            # de ΔE queda en [-1, 1.5], y empeoramientos infactibles se aceptan con
            # probabilidad ≈ exp(-1.5) ≈ 22% al inicio (exploración sana).
            e_curr = -current.utility if current.hard_ok else self.hard_violation_penalty
            e_neigh = -neighbor.utility if neighbor.hard_ok else self.hard_violation_penalty
            delta_e = e_neigh - e_curr

            accept = self._accept(delta_e, t)
            history.temperatures.append(t)
            history.energies.append(e_neigh)
            history.accepted.append(accept)

            if accept:
                current = neighbor

            if current.hard_ok and current.utility > best.utility:
                best = current
            history.best_energy.append(-best.utility if best.hard_ok else 1.0)

            log.debug(
                "SA step=%d T=%.3f ΔE=%+.3f accept=%s U_curr=%.3f U_best=%.3f",
                step, t, delta_e, accept,
                current.utility if current.hard_ok else 0.0,
                best.utility if best.hard_ok else 0.0,
            )

            if best.hard_ok and best.utility >= self.threshold_utility:
                break

            # Enfriamiento geométrico
            t *= self.alpha

        best.iterations = len(history.temperatures)
        self.history = history
        return best
