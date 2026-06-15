"""Tests de solvers con LLM y judge mockeados."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from solver import build_solver
from solver.beam_search import BeamSolver
from solver.naive import NaiveSolver
from solver.self_refine import SelfRefineSolver
from solver.simulated_annealing import SimulatedAnnealingSolver
from src.problem import HardConstraint, Instance, SoftConstraint


def make_instance() -> Instance:
    return Instance(
        id="t1",
        prompt="Mensaje de prueba.",
        hard=HardConstraint(min_len=10, max_len=80, required_words=["hola"], forbidden_words=["malo"]),
        soft=SoftConstraint(tone="amigable", intent="saludar",
                            weights={"tone": 0.4, "intent": 0.4, "coherence": 0.1, "naturalness": 0.1}),
    )


def make_mock_llm(responses: list[str]):
    """LLM que devuelve la siguiente respuesta de la lista en cada llamada."""
    llm = MagicMock()
    llm.ask = MagicMock(side_effect=responses + responses * 10)  # repetir para seguridad
    llm.chat = llm.ask
    return llm


def make_mock_judge(scores: dict[str, float]):
    """Judge que siempre devuelve el mismo JSON."""
    import json as _json
    llm = MagicMock()
    llm.ask = MagicMock(return_value=_json.dumps(scores))
    llm.chat = llm.ask
    return llm


def test_naive_solver_returns_valid_solution():
    inst = make_instance()
    gen = make_mock_llm(["hola amigo, ¿cómo estás hoy?"])
    judge = make_mock_judge({"tone": 0.9, "intent": 0.9, "coherence": 0.9, "naturalness": 0.9})
    solver = NaiveSolver(gen, judge, n_initial=1)

    sol = solver.solve(inst)
    assert sol.hard_ok
    assert sol.utility > 0.8


def test_naive_solver_fails_when_required_missing():
    inst = make_instance()
    gen = make_mock_llm(["buenos días amigo"])  # sin 'hola'
    judge = make_mock_judge({"tone": 1, "intent": 1, "coherence": 1, "naturalness": 1})
    solver = NaiveSolver(gen, judge, n_initial=1)
    sol = solver.solve(inst)
    assert not sol.hard_ok
    assert any("missing_required" in v for v in sol.violations)


def test_self_refine_repairs_short_messages():
    inst = make_instance()
    # primer intento muy corto, reparación devuelve algo válido
    gen = make_mock_llm([
        "hola",                                          # demasiado corto
        "hola amigo, ¿cómo estás esta semana?",          # reparación
    ])
    judge = make_mock_judge({"tone": 0.9, "intent": 0.9, "coherence": 0.9, "naturalness": 0.9})
    solver = SelfRefineSolver(gen, judge, max_iter=2, threshold=0.85, repair_attempts=2)
    sol = solver.solve(inst)
    assert sol.hard_ok


def test_beam_solver_returns_best_candidate():
    inst = make_instance()
    gen = make_mock_llm([
        "hola amigo uno\nhola amigo dos\nhola amigo tres\nhola amigo cuatro",  # primera tanda
        "hola amigo expandido",  # expansiones
    ])
    judge = make_mock_judge({"tone": 0.9, "intent": 0.9, "coherence": 0.8, "naturalness": 0.9})
    solver = BeamSolver(gen, judge, beam_width=2, max_iter=2, threshold=0.85, repair_attempts=1)
    sol = solver.solve(inst)
    assert sol.hard_ok
    assert sol.utility > 0


def test_build_solver_dispatches_correctly():
    inst = make_instance()
    gen = make_mock_llm(["hola amigo cómo estás"])
    judge = make_mock_judge({"tone": 1, "intent": 1, "coherence": 1, "naturalness": 1})

    for kind, klass in [
        ("beam", BeamSolver),
        ("self_refine", SelfRefineSolver),
        ("naive", NaiveSolver),
        ("simulated_annealing", SimulatedAnnealingSolver),
        ("sa", SimulatedAnnealingSolver),
    ]:
        solver = build_solver({"type": kind}, gen, judge)
        assert isinstance(solver, klass)


def test_build_solver_rejects_unknown():
    with pytest.raises(ValueError):
        build_solver({"type": "unknown"}, MagicMock(), MagicMock())
