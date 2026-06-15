"""Factory de solvers."""
from __future__ import annotations

from llm.client import LLMClient

from .base import Solver
from .beam_search import BeamSolver
from .naive import NaiveSolver
from .self_refine import SelfRefineSolver
from .simulated_annealing import SimulatedAnnealingSolver
from .tot import ToTSolver


def build_solver(cfg: dict, gen_llm: LLMClient, judge_llm: LLMClient) -> Solver:
    """Construye el solver indicado en config."""
    kind = cfg.get("type", "beam").lower()
    params = {k: v for k, v in cfg.items() if k != "type"}

    if kind == "beam":
        return BeamSolver(gen_llm, judge_llm, **params)
    if kind == "self_refine":
        return SelfRefineSolver(gen_llm, judge_llm, **params)
    if kind == "tot":
        return ToTSolver(gen_llm, judge_llm, **params)
    if kind == "naive":
        return NaiveSolver(gen_llm, judge_llm, **params)
    if kind in ("sa", "simulated_annealing"):
        return SimulatedAnnealingSolver(gen_llm, judge_llm, **params)
    raise ValueError(f"Solver desconocido: {kind!r}")


__all__ = [
    "Solver",
    "BeamSolver",
    "SelfRefineSolver",
    "ToTSolver",
    "NaiveSolver",
    "SimulatedAnnealingSolver",
    "build_solver",
]
