"""Comparación de MODELOS de distinto tamaño (pregunta de investigación Q2).

Pregunta de investigación:
    ¿Necesitamos un modelo grande, o uno pequeño basta?

Procedimiento experimental:
    1. Para cada modelo de la lista en configs/model_comparison.yaml:
         a) El usuario carga ese modelo en LM Studio (uno a la vez).
         b) Lanza este script con --model <nombre>.
         c) Se ejecuta el mismo solver sobre el mismo dataset y semilla.
    2. Una vez ejecutados todos, llamar a este script con --analyze para
       producir la tabla comparativa y los gráficos del informe.

Uso típico:
    # Con Llama 3.2 3B disponible en LM Studio:
    python -m experiments.model_comparison --model small_3b

    # Con Qwen3 8B disponible en LM Studio:
    python -m experiments.model_comparison --model large_8b

    # Cuando hayas ejecutado todos los modelos:
    python -m experiments.model_comparison --analyze
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from llm.client import LLMClient
from solver import build_solver
from src.problem import Instance
from src.utils.logging import setup_logging
from validation.metrics import aggregate


def load_cfg(path: str) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def load_instances(path: str, limit: int = 0) -> list[Instance]:
    insts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            insts.append(Instance.from_dict(json.loads(line)))
    return insts[:limit] if limit > 0 else insts


def run_single_model(cfg: dict, model_entry: dict, limit: int, log) -> Path:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_entry["name"]
    model_id = model_entry["id"]
    log.info("=== Modelo: %s (%s) ===", model_name, model_id)

    llm_cfg = cfg.get("llm", {})
    suffix = model_entry.get("prompt_suffix", "")
    gen_llm = LLMClient(
        model=model_id,
        temperature=llm_cfg.get("temperature_gen", 0.9),
        use_cache=llm_cfg.get("use_cache", True),
        prompt_suffix=suffix,
    )
    judge_llm = LLMClient(
        model=model_id,
        temperature=llm_cfg.get("temperature_judge", 0.0),
        use_cache=llm_cfg.get("use_cache", True),
        prompt_suffix=suffix,
    )
    solver = build_solver(cfg["solver"], gen_llm, judge_llm)

    insts = load_instances(cfg["dataset"], limit)
    n_seeds = cfg.get("n_seeds", 3)
    rows = []
    sols = []

    pbar = tqdm(total=len(insts) * n_seeds, desc=f"[{model_name}]")
    for inst in insts:
        for seed in range(n_seeds):
            t0 = time.time()
            sol = solver.solve(inst)
            dt = time.time() - t0
            sols.append(sol)
            rows.append({
                "model": model_name,
                "model_id": model_id,
                "params_b": model_entry.get("approx_params_b", 0),
                "ram_gb": model_entry.get("approx_ram_gb", 0),
                "instance": inst.id,
                "difficulty": getattr(inst, "difficulty", "unknown"),
                "seed": seed,
                "hard_ok": sol.hard_ok,
                "utility": sol.utility if sol.hard_ok else 0.0,
                "iterations": sol.iterations,
                "latency_s": round(dt, 3),
                "text": sol.text,
            })
            pbar.update(1)
    pbar.close()

    out_path = out_dir / f"{model_name}__runs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = aggregate(sols)
    metrics.update({
        "model": model_name,
        "params_b": model_entry.get("approx_params_b", 0),
        "ram_gb": model_entry.get("approx_ram_gb", 0),
        "mean_latency_s": sum(r["latency_s"] for r in rows) / len(rows),
        "llm_calls": gen_llm.stats["calls"] + judge_llm.stats["calls"],
    })
    with open(out_dir / f"{model_name}__metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log.info("  HCR=%.2f  U=%.3f  latencia=%.2fs",
             metrics["HCR"], metrics["U_total"], metrics["mean_latency_s"])
    return out_path


def analyze(cfg: dict, log) -> None:
    out_dir = Path(cfg["output_dir"])
    all_rows = []
    for path in out_dir.glob("*__runs.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))
    if not all_rows:
        log.warning("Sin datos para analizar en %s", out_dir)
        return

    df = pd.DataFrame(all_rows)
    summary = df.groupby("model").agg(
        params_b=("params_b", "first"),
        ram_gb=("ram_gb", "first"),
        HCR=("hard_ok", "mean"),
        U_mean=("utility", "mean"),
        U_std=("utility", "std"),
        latency_s=("latency_s", "mean"),
        iterations=("iterations", "mean"),
    ).round(4).sort_values("params_b")

    print("\n=== Comparativa de modelos ===")
    print(summary.to_string())
    summary.to_csv(out_dir / "summary.csv")

    # Gráfico 1: tamaño vs utilidad
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(summary["params_b"], summary["U_mean"],
                yerr=summary["U_std"], marker="o", capsize=4, lw=2, color="steelblue")
    for idx, row in summary.iterrows():
        ax.annotate(idx, (row["params_b"], row["U_mean"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Parámetros del modelo (mil millones)")
    ax.set_ylabel("Utilidad media U(M) ± σ")
    ax.set_title("¿Necesitamos un modelo grande? — Utilidad vs tamaño")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_size_vs_utility.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: latencia vs utilidad
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(summary["latency_s"], summary["U_mean"], s=100,
               c=summary["params_b"], cmap="viridis")
    for idx, row in summary.iterrows():
        ax.annotate(f"{idx}\n({row['params_b']:.1f}B)",
                    (row["latency_s"], row["U_mean"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Latencia media por instancia (s)")
    ax.set_ylabel("Utilidad media U(M)")
    ax.set_title("Compromiso utilidad / coste por modelo")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_latency_vs_utility.png", dpi=150)
    plt.close(fig)

    # Gráfico 3: HCR por dificultad y modelo
    if "difficulty" in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        pivot = df.groupby(["model", "difficulty"])["hard_ok"].mean().unstack()
        pivot.plot(kind="bar", ax=ax)
        ax.set_ylabel("HCR (% C_h satisfechas)")
        ax.set_title("HCR por modelo y dificultad")
        ax.set_ylim(0, 1)
        ax.legend(title="Dificultad")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        fig.savefig(out_dir / "fig_hcr_by_difficulty.png", dpi=150)
        plt.close(fig)

    log.info("Análisis comparativo guardado en %s", out_dir)


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_comparison.yaml")
    ap.add_argument("--model",
                    help="nombre del modelo a ejecutar (de la lista del YAML). "
                         "Si se omite, ejecuta TODOS secuencialmente.")
    ap.add_argument("--analyze", action="store_true",
                    help="Solo genera el análisis sobre los runs ya guardados.")
    ap.add_argument("--limit", type=int, default=0,
                    help="limita nº de instancias (debug)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    log = setup_logging(level="INFO")

    if args.analyze:
        analyze(cfg, log)
        return 0

    models = cfg["models"]
    if args.model:
        models = [m for m in models if m["name"] == args.model]
        if not models:
            log.error("Modelo %r no está en %s", args.model, args.config)
            return 2

    for m in models:
        run_single_model(cfg, m, args.limit, log)

    analyze(cfg, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
