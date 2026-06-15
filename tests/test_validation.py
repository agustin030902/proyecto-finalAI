"""Tests del validador duro y métricas — no requieren LLM."""
from __future__ import annotations

from src.problem import HardConstraint, Instance, SoftConstraint, Solution
from validation.hard import validate_hard, violation_summary
from validation.metrics import aggregate, diversity_index, hcr, scs, ttr, u_total


def test_validate_hard_all_ok():
    c = HardConstraint(min_len=10, max_len=50, required_words=["hola"], forbidden_words=["adios"])
    ok, viol = validate_hard("hola amigo, qué tal", c)
    assert ok
    assert viol == []


def test_validate_hard_too_short():
    c = HardConstraint(min_len=20, max_len=50)
    ok, viol = validate_hard("hola", c)
    assert not ok
    assert any("too_short" in v for v in viol)


def test_validate_hard_too_long():
    c = HardConstraint(min_len=1, max_len=5)
    ok, viol = validate_hard("muy largo", c)
    assert not ok
    assert any("too_long" in v for v in viol)


def test_validate_hard_missing_required():
    c = HardConstraint(min_len=1, max_len=50, required_words=["gracias"])
    ok, viol = validate_hard("hola amigo", c)
    assert not ok
    assert "missing_required:gracias" in viol


def test_validate_hard_forbidden_present():
    c = HardConstraint(min_len=1, max_len=50, forbidden_words=["urgente"])
    ok, viol = validate_hard("este mensaje es urgente", c)
    assert not ok
    assert "contains_forbidden:urgente" in viol


def test_word_match_is_word_boundary():
    """'gracias' debe matchear, pero 'desgraciado' NO debe match 'gracias'."""
    c = HardConstraint(min_len=1, max_len=100, required_words=["gracias"])
    ok, _ = validate_hard("eres un desgraciado", c)
    assert not ok  # 'gracias' como palabra completa no aparece


def test_case_insensitive():
    c = HardConstraint(min_len=1, max_len=50, required_words=["Hola"])
    ok, _ = validate_hard("HOLA mundo", c)
    assert ok


def test_violation_summary():
    assert violation_summary([]) == "(sin violaciones)"
    assert "too_short" in violation_summary(["too_short:5<10", "missing_required:x"])


def test_metrics_hcr_scs():
    sols = [
        Solution(text="a", hard_ok=True, soft_scores={"tone": 0.8}, utility=0.8),
        Solution(text="b", hard_ok=True, soft_scores={"tone": 0.5}, utility=0.5),
        Solution(text="c", hard_ok=False, utility=0.0),
    ]
    assert abs(hcr(sols) - 2 / 3) < 1e-6
    assert abs(u_total(sols) - (0.8 + 0.5 + 0.0) / 3) < 1e-6
    assert scs(sols) > 0


def test_ttr_and_diversity():
    assert ttr("hola hola hola") < ttr("hola amigo qué tal")
    assert diversity_index(["hola amigo", "qué tal cosas"]) > 0
    assert diversity_index([]) == 0.0


def test_aggregate_returns_all_keys():
    sols = [Solution(text="abc", hard_ok=True, soft_scores={"tone": 1.0}, utility=1.0)]
    out = aggregate(sols)
    assert {"HCR", "SCS", "U_total", "DivIndex", "avg_iter"} <= set(out.keys())


def test_instance_from_dict_preserves_difficulty():
    """Regresión: el campo difficulty del JSONL DEBE llegar a la instancia."""
    d = {
        "id": "x1",
        "prompt": "test",
        "difficulty": "hard",
        "hard": {"min_len": 10, "max_len": 50, "required_words": [], "forbidden_words": [], "language": "es"},
        "soft": {"tone": "formal", "intent": "test", "weights": {"tone": 1.0}},
    }
    inst = Instance.from_dict(d)
    assert inst.difficulty == "hard"


def test_instance_from_dict_defaults_difficulty():
    """Si el JSONL no trae difficulty, se asigna 'unknown'."""
    d = {
        "id": "x1",
        "prompt": "test",
        "hard": {"min_len": 10, "max_len": 50, "required_words": [], "forbidden_words": [], "language": "es"},
        "soft": {"tone": "formal", "intent": "test", "weights": {"tone": 1.0}},
    }
    inst = Instance.from_dict(d)
    assert inst.difficulty == "unknown"


def test_instance_roundtrip_keeps_difficulty():
    """to_dict() debe incluir difficulty para que el roundtrip funcione."""
    d = {
        "id": "x1",
        "prompt": "test",
        "difficulty": "medium",
        "hard": {"min_len": 10, "max_len": 50, "required_words": [], "forbidden_words": [], "language": "es"},
        "soft": {"tone": "formal", "intent": "test", "weights": {"tone": 1.0}},
    }
    inst = Instance.from_dict(d)
    out = inst.to_dict()
    assert out["difficulty"] == "medium"
