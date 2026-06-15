"""Análisis estadístico y gráficos del benchmark.

Lee experiments/results/*__solutions.jsonl, hace tests de Wilcoxon pareados
entre configuraciones, y produce los gráficos del informe.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


def load_all_solutions(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in results_dir.glob("*__solutions.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def wilcoxon_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tests pareados entre todas las configuraciones (Wilcoxon signed-rank)."""
    configs = sorted(df["config"].unique())
    pivot = df.pivot_table(
        index=["instance", "seed"], columns="config", values="utility", aggfunc="mean"
    ).dropna()
    results = []
    for a, b in combinations(configs, 2):
        if len(pivot) < 5:
            continue
        try:
            stat, p = stats.wilcoxon(pivot[a], pivot[b])
            results.append({"A": a, "B": b, "statistic": stat, "p_value": p,
                            "mean_diff": (pivot[a] - pivot[b]).mean()})
        except ValueError:
            pass
    return pd.DataFrame(results)


def plot_utility_by_config(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    df.groupby("config")["utility"].mean().sort_values().plot(
        kind="barh", ax=ax, color="steelblue"
    )
    ax.set_xlabel("Utilidad media U(M)")
    ax.set_title("Utilidad media por configuración")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_hcr_by_difficulty(df: pd.DataFrame, out: Path) -> None:
    if "difficulty" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = df.groupby(["config", "difficulty"])["hard_ok"].mean().unstack()
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("HCR (% restricciones duras cumplidas)")
    ax.set_title("HCR por configuración y dificultad")
    ax.set_ylim(0, 1)
    ax.legend(title="Dificultad")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_latency_vs_utility(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = df.groupby("config").agg(
        utility=("utility", "mean"),
        latency=("latency_s", "mean"),
    )
    ax.scatter(agg["latency"], agg["utility"], s=80, c="darkorange")
    for cfg, row in agg.iterrows():
        ax.annotate(cfg, (row["latency"], row["utility"]), fontsize=8)
    ax.set_xlabel("Latencia media (s)")
    ax.set_ylabel("Utilidad media U(M)")
    ax.set_title("Compromiso utilidad vs coste")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results")
    args = ap.parse_args()

    results_dir = Path(args.results)
    df = load_all_solutions(results_dir)
    if df.empty:
        print("Sin datos en", results_dir)
        return 1

    print(f"Cargadas {len(df)} soluciones de {df['config'].nunique()} configuraciones")
    print(df.groupby("config")[["hard_ok", "utility", "latency_s"]].mean().round(3))

    plot_utility_by_config(df, results_dir / "fig_utility_by_config.png")
    plot_hcr_by_difficulty(df, results_dir / "fig_hcr_by_difficulty.png")
    plot_latency_vs_utility(df, results_dir / "fig_latency_vs_utility.png")

    wilc = wilcoxon_table(df)
    if not wilc.empty:
        wilc_path = results_dir / "wilcoxon.csv"
        wilc.to_csv(wilc_path, index=False)
        print(f"\nTests de Wilcoxon guardados en {wilc_path}")
        print(wilc.round(4).to_string(index=False))

    print(f"\nGráficos guardados en {results_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
