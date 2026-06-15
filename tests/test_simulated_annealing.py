"""Tests del solver de Simulated Annealing — sin tocar ningún LLM real."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

from solver.simulated_annealing import SimulatedAnnealingSolver
from src.problem import HardConstraint, Instance, SoftConstraint


def make_instance() -> Instance:
    return Instance(
        id="sa_test",
        prompt="Mensaje de prueba.",
        hard=HardConstraint(min_len=10, max_len=80,
                            required_words=["hola"], forbidden_words=["malo"]),
        soft=SoftConstraint(
            tone="amigable", intent="saludar",
            weights={"tone": 0.4, "intent": 0.4, "coherence": 0.1, "naturalness": 0.1},
        ),
    )


def make_mock_gen(responses):
    m = MagicMock()
    m.ask = MagicMock(side_effect=responses + responses * 50)
    m.chat = m.ask
    return m


def make_mock_judge(scores):
    m = MagicMock()
    m.ask = MagicMock(return_value=json.dumps(scores))
    m.chat = m.ask
    return m


def test_sa_basic_run_completes():
    """SA debe completar sin errores y devolver una Solution."""
    inst = make_instance()
    gen = make_mock_gen([
        "hola amigo cómo estás",                # estado inicial
        "hola amigo, qué tal va todo",          # vecino 1
        "hola amigo, espero que estés bien",    # vecino 2
        "hola amigo, mucho gusto",              # vecino 3
    ])
    judge = make_mock_judge({"tone": 0.8, "intent": 0.8, "coherence": 0.8, "naturalness": 0.8})

    solver = SimulatedAnnealingSolver(
        gen, judge, t0=1.0, alpha=0.9, max_iter=3, threshold_utility=0.99, seed=42,
    )
    sol = solver.solve(inst)

    assert sol.text != ""
    assert sol.hard_ok
    assert solver.history is not None
    assert len(solver.history.temperatures) <= 3


def test_sa_metropolis_accepts_better():
    """ΔE < 0 (mejora) siempre debe aceptarse."""
    solver = SimulatedAnnealingSolver(MagicMock(), MagicMock(), seed=1)
    solver._t_now = 0.5
    assert solver._accept(delta_e=-0.5, t=0.5) is True
    assert solver._accept(delta_e=-0.001, t=0.5) is True


def test_sa_metropolis_zero_temperature():
    """A T=0 nunca acepta empeoramientos."""
    solver = SimulatedAnnealingSolver(MagicMock(), MagicMock(), seed=1)
    assert solver._accept(delta_e=0.1, t=0.0) is False


def test_sa_deterministic_with_seed():
    """Mismo seed → misma secuencia de decisiones de Metropolis."""
    s1 = SimulatedAnnealingSolver(MagicMock(), MagicMock(), seed=123)
    s2 = SimulatedAnnealingSolver(MagicMock(), MagicMock(), seed=123)
    seq1 = [s1._accept(0.1, 0.5) for _ in range(20)]
    seq2 = [s2._accept(0.1, 0.5) for _ in range(20)]
    assert seq1 == seq2


def test_sa_cooling_schedule_decreases():
    """Verifica que la temperatura decrece geométricamente."""
    inst = make_instance()
    gen = make_mock_gen(["hola amigo prueba inicial"])
    judge = make_mock_judge({"tone": 0.5, "intent": 0.5, "coherence": 0.5, "naturalness": 0.5})
    solver = SimulatedAnnealingSolver(
        gen, judge, t0=1.0, alpha=0.8, max_iter=5, threshold_utility=2.0, seed=42,
    )
    solver.solve(inst)
    temps = solver.history.temperatures
    # T_t debe ser estrictamente decreciente
    assert all(temps[i] > temps[i + 1] for i in range(len(temps) - 1))
    # Y empezar cerca de t0
    assert abs(temps[0] - 1.0) < 1e-6
