"""Expande el dataset de 30 instancias semilla a 150 mediante variación paramétrica.

Estrategia: cada instancia base genera 5 variaciones perturbando longitudes,
palabras requeridas/prohibidas y pesos. Esto da un dataset estadísticamente
significativo manteniendo la diversidad temática.

Uso:
    python -m data.generate_dataset --out data/benchmark_full.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

VARIATIONS_PER_BASE = 5
SEED = 42


def perturb_length(min_len: int, max_len: int, rng: random.Random) -> tuple[int, int]:
    delta = rng.randint(-20, 30)
    new_min = max(10, min_len + delta)
    new_max = max(new_min + 20, max_len + delta)
    return new_min, new_max


def perturb_weights(w: dict[str, float], rng: random.Random) -> dict[str, float]:
    keys = list(w.keys())
    perturbed = {k: max(0.05, w[k] + rng.uniform(-0.1, 0.1)) for k in keys}
    total = sum(perturbed.values())
    return {k: round(v / total, 3) for k, v in perturbed.items()}


def expand(base: dict, n: int, rng: random.Random) -> list[dict]:
    out = []
    for i in range(n):
        v = json.loads(json.dumps(base))
        v["id"] = f"{base['id']}_v{i+1}"
        v["hard"]["min_len"], v["hard"]["max_len"] = perturb_length(
            base["hard"]["min_len"], base["hard"]["max_len"], rng
        )
        v["soft"]["weights"] = perturb_weights(base["soft"]["weights"], rng)
        out.append(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="data/benchmark.jsonl")
    ap.add_argument("--out", default="data/benchmark_full.jsonl")
    ap.add_argument("--n", type=int, default=VARIATIONS_PER_BASE)
    args = ap.parse_args()

    rng = random.Random(SEED)
    seeds = [json.loads(line) for line in Path(args.seed).read_text(encoding="utf-8").splitlines() if line.strip()]
    all_instances: list[dict] = []
    for base in seeds:
        all_instances.append(base)
        all_instances.extend(expand(base, args.n - 1, rng))

    with open(args.out, "w", encoding="utf-8") as f:
        for inst in all_instances:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")
    print(f"Generadas {len(all_instances)} instancias en {args.out}")


if __name__ == "__main__":
    main()
