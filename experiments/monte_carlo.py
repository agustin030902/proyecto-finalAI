"""Estudio de Monte Carlo: caracteriza la distribución de utilidad.

Para cada (instancia, configuración) ejecuta N réplicas con semillas distintas
y reporta media, desviación típica e intervalos de confianza al 95%.

Esto responde a la pregunta de simulación: ¿qué tan estable es el resultado?
¿Cuánto varía entre ejecuciones por culpa del muestreo estocástico del LLM?

Uso:
    python -m experiments.monte_carlo --config configs/default.yaml \\
        --instances data/benchmark.jsonl --n-trials 20 --limit 5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from dotenv import load_dotenv
from scipy import stats
from tqdm import tqdm

from llm.client import LLMClient
from solver import build_solver
from src.problem import Instance
from src.utils.logging import setup_logging


def load_instances(path: str, limit: int = 0) -> list[Instance]:
    insts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            insts.append(Instance.from_dict(json.loads(line)))
    return insts[:limit] if limit > 0 else insts


def confidence_interval_95(values: list[float]) -> tuple[float, float]:
    """IC 95% asumiendo aproximación normal (t-Student para n pequeño)."""
    if len(values) < 2:
        return (0.0, 0.0)
    m = mean(values)
    sd = stdev(values)
    n = len(values)
    se = sd / (n ** 0.5)
    t = stats.t.ppf(0.975, df=n - 1)
    return (m - t * se, m + t * se)


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--instances", default="data/benchmark.jsonl")
    ap.add_argument("--n-trials", type=int, default=20,
                    help="nº de réplicas Monte Carlo por instancia")
    ap.add_argument("--limit", type=int, default=5,
                    help="máximo de instancias a evaluar")
    ap.add_argument("--out", default="experiments/results/monte_carlo")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(level="INFO", file=str(out_dir / "monte_carlo.log"))

    insts = load_instances(args.instances, args.limit)
    log.info("MC sobre %d instancias × %d réplicas", len(insts), args.n_trials)

    # IMPORTANTE: caché desactivada para MC, queremos variabilidad real entre trials.
    gen_llm = LLMClient(
        model=cfg["llm"]["generator"],
        temperature=cfg["llm"].get("temperature_gen", 0.9),
        use_cache=False,
    )
    judge_llm = LLMClient(
        model=cfg["llm"]["judge"],
        temperature=cfg["llm"].get("temperature_judge", 0.0),
        use_cache=True,    # el judge sí cachea: mismo texto → misma evaluación
    )
    solver = build_solver(cfg["solver"], gen_llm, judge_llm)

    rows = []
    pbar = tqdm(total=len(insts) * args.n_trials)
    for inst in insts:
        utils = []
        hard_oks = []
        latencies = []
        for trial in range(args.n_trials):
            t0 = time.time()
            sol = solver.solve(inst)
            dt = time.time() - t0
            utils.append(sol.utility if sol.hard_ok else 0.0)
            hard_oks.append(1 if sol.hard_ok else 0)
            latencies.append(dt)
            rows.append({
                "instance": inst.id,
                "trial": trial,
                "utility": sol.utility if sol.hard_ok else 0.0,
                "hard_ok": sol.hard_ok,
                "latency_s": dt,
                "iterations": sol.iterations,
            })
            pbar.update(1)

        ci_lo, ci_hi = confidence_interval_95(utils)
        log.info(
            "  %s: U_mean=%.3f ± %.3f  CI95=[%.3f, %.3f]  HCR=%.0f%%",
            inst.id,
            mean(utils), stdev(utils) if len(utils) > 1 else 0.0,
            ci_lo, ci_hi,
            100 * mean(hard_oks),
        )
    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "monte_carlo_raw.csv", index=False)

    summary = df.groupby("instance").agg(
        utility_mean=("utility", "mean"),
        utility_std=("utility", "std"),
        hcr=("hard_ok", "mean"),
        latency_mean=("latency_s", "mean"),
    ).round(4)
    summary.to_csv(out_dir / "monte_carlo_summary.csv")
    print(summary)

    # Gráfico 1: distribución de utilidad por instancia (boxplot)
    fig, ax = plt.subplots(figsize=(10, 5))
    df.boxplot(column="utility", by="instance", ax=ax)
    ax.set_title("Distribución Monte Carlo de U(M) por instancia")
    ax.set_ylabel("Utilidad U(M)")
    plt.suptitle("")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "fig_mc_boxplot.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: histograma agregado
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["utility"], bins=20, color="steelblue", edgecolor="black")
    ax.set_xlabel("Utilidad U(M)")
    ax.set_ylabel("Frecuencia")
    ax.set_title(f"Distribución global de utilidad ({len(df)} muestras)")
    plt.tight_layout()
    fig.savefig(out_dir / "fig_mc_histogram.png", dpi=150)
    plt.close(fig)

    log.info("Resultados Monte Carlo guardados en %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
