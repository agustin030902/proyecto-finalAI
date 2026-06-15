"""Re-exporta el evaluador blando desde llm/judge para mantener la separación.

validation/ describe QUÉ se evalúa; llm/judge cómo se evalúa.
"""
from llm.judge import evaluate_soft, utility

__all__ = ["evaluate_soft", "utility"]
