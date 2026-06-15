"""Punto de entrada CLI del proyecto.

Uso:
    python -m src.main --config configs/default.yaml --instance data/example.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.problem import Instance
from src.utils.logging import setup_logging
from llm.client import LLMClient
from solver import build_solver


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_instance(path: str) -> Instance:
    with open(path, encoding="utf-8") as f:
        return Instance.from_dict(json.load(f))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Generador de mensajes con restricciones")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--instance", required=True, help="Ruta a un JSON con una instancia")
    ap.add_argument("--output", help="Ruta opcional para guardar la solución como JSON")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    log = setup_logging(**cfg.get("logging", {}))

    log.info("Cargando instancia desde %s", args.instance)
    inst = load_instance(args.instance)

    log.info("Inicializando clientes LLM (generator=%s, judge=%s)",
             cfg["llm"]["generator"], cfg["llm"]["judge"])
    gen_llm = LLMClient(
        model=cfg["llm"]["generator"],
        temperature=cfg["llm"].get("temperature_gen", 0.9),
        use_cache=cfg["llm"].get("use_cache", True),
    )
    judge_llm = LLMClient(
        model=cfg["llm"]["judge"],
        temperature=cfg["llm"].get("temperature_judge", 0.0),
        use_cache=cfg["llm"].get("use_cache", True),
    )

    solver = build_solver(cfg["solver"], gen_llm, judge_llm)
    log.info("Resolviendo con solver=%s", cfg["solver"]["type"])
    sol = solver.solve(inst)

    out = {
        "instance_id": inst.id,
        "text": sol.text,
        "hard_ok": sol.hard_ok,
        "soft_scores": sol.soft_scores,
        "utility": sol.utility,
        "violations": sol.violations,
        "iterations": sol.iterations,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        log.info("Solución guardada en %s", args.output)

    return 0 if sol.hard_ok else 1


if __name__ == "__main__":
    sys.exit(main())
