"""Métricas globales del benchmark.

- HCR  (Hard Constraint Rate):   fracción de instancias con todas las restricciones duras OK.
- SCS  (Soft Constraint Score):  media de la suma ponderada de scores blandos.
- U_total: media de U(M) (vale 0 si la dura falla).
- DivIndex: 1 - self-BLEU aproximado vía TTR (Type-Token Ratio).
"""
from __future__ import annotations

from collections.abc import Iterable
from statistics import mean

from src.problem import Solution


def hcr(solutions: Iterable[Solution]) -> float:
    sols = list(solutions)
    if not sols:
        return 0.0
    return sum(1 for s in sols if s.hard_ok) / len(sols)


def scs(solutions: Iterable[Solution]) -> float:
    sols = [s for s in solutions if s.hard_ok]
    if not sols:
        return 0.0
    return mean(sum(s.soft_scores.values()) / max(1, len(s.soft_scores)) for s in sols)


def u_total(solutions: Iterable[Solution]) -> float:
    sols = list(solutions)
    if not sols:
        return 0.0
    return mean(s.utility if s.hard_ok else 0.0 for s in sols)


def ttr(text: str) -> float:
    tokens = text.lower().split()
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def diversity_index(texts: Iterable[str]) -> float:
    """Proxy: media de TTR cruzados entre todos los pares (Jaccard de palabras)."""
    texts = [t for t in texts if t]
    if len(texts) < 2:
        return 0.0
    n = len(texts)
    sims = []
    for i in range(n):
        si = set(texts[i].lower().split())
        for j in range(i + 1, n):
            sj = set(texts[j].lower().split())
            if not si or not sj:
                continue
            sims.append(len(si & sj) / len(si | sj))
    return 1.0 - (mean(sims) if sims else 0.0)


def aggregate(solutions: list[Solution]) -> dict[str, float]:
    return {
        "HCR": hcr(solutions),
        "SCS": scs(solutions),
        "U_total": u_total(solutions),
        "DivIndex": diversity_index([s.text for s in solutions]),
        "avg_iter": mean(s.iterations for s in solutions) if solutions else 0.0,
    }
