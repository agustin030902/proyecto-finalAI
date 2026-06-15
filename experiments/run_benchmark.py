"""Ejecuta todas las configuraciones del estudio comparativo sobre el dataset.

Salida:
    experiments/results/<config_name>__solutions.jsonl  (todas las soluciones)
    experiments/results/<config_name>__metrics.json     (agregados por config)
    experiments/results/summary.csv                     (tabla maestra)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from llm.client import LLMClient
from solver import build_solver
from src.problem import Instance
from src.utils.logging import setup_logging
from validation.metrics import aggregate


def load_dataset(path: str) -> list[Instance]:
    insts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            insts.append(Instance.from_dict(json.loads(line)))
    return insts


def run_config(
    name: str,
    cfg_solver: dict,
    instances: list[Instance],
    gen_llm: LLMClient,
    judge_llm: LLMClient,
    n_seeds: int,
    output_dir: Path,
    log,
) -> dict:
    solver = build_solver(cfg_solver, gen_llm, judge_llm)
    all_sols = []
    rows_out = []

    pbar = tqdm(total=len(instances) * n_seeds, desc=f"[{name}]", leave=False)
    for inst in instances:
        for seed in range(n_seeds):
            t0 = time.time()
            sol = solver.solve(inst)
            dt = time.time() - t0
            all_sols.append(sol)
            rows_out.append({
                "config": name,
                "instance": inst.id,
                "difficulty": getattr(inst, "difficulty", "unknown"),
                "seed": seed,
                "hard_ok": sol.hard_ok,
                "utility": sol.utility,
                "iterations": sol.iterations,
                "text": sol.text,
                "soft_scores": sol.soft_scores,
                "violations": sol.violations,
                "latency_s": round(dt, 3),
            })
            pbar.update(1)
    pbar.close()

    # persistir soluciones detalladas
    sol_path = output_dir / f"{name}__solutions.jsonl"
    with open(sol_path, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # métricas agregadas
    metrics = aggregate(all_sols)
    metrics["config"] = name
    metrics["llm_calls"] = gen_llm.stats["calls"] + judge_llm.stats["calls"]
    metrics["cache_hits"] = gen_llm.stats["cache_hits"] + judge_llm.stats["cache_hits"]
    with open(output_dir / f"{name}__metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    log.info("[%s] HCR=%.2f SCS=%.3f U=%.3f", name,
             metrics["HCR"], metrics["SCS"], metrics["U_total"])
    return metrics


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--limit", type=int, default=0, help="limita nº de instancias (debug)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    log = setup_logging(level="INFO", file="experiments/results/run.log")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    instances = load_dataset(cfg["dataset"])
    if args.limit > 0:
        instances = instances[: args.limit]
    log.info("Cargadas %d instancias", len(instances))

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

    all_metrics = []
    for solver_cfg in cfg["configurations"]:
        name = solver_cfg["name"]
        log.info("=== Ejecutando configuración: %s ===", name)
        metrics = run_config(
            name=name,
            cfg_solver={k: v for k, v in solver_cfg.items() if k != "name"},
            instances=instances,
            gen_llm=gen_llm,
            judge_llm=judge_llm,
            n_seeds=cfg.get("n_seeds", 1),
            output_dir=output_dir,
            log=log,
        )
        all_metrics.append(metrics)

    summary = pd.DataFrame(all_metrics)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info("Resumen guardado en %s", summary_path)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
