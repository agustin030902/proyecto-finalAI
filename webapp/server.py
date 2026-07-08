"""Demo web interactiva del generador de mensajes con restricciones.

Servidor HTTP mínimo (solo librería estándar) que expone el pipeline
CSP + LLM detrás de una página web para probar instancias a mano.

Uso:
    python -m webapp.server [--port 8000] [--config configs/default.yaml]

Requiere el servidor de LM Studio corriendo (lms server start --port 1234).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from llm.client import LLMClient
from solver import build_solver
from src.problem import HardConstraint, Instance, SoftConstraint

ROOT = Path(__file__).resolve().parent.parent
INDEX = Path(__file__).resolve().parent / "index.html"

# Parámetros aceptados por cada solver (el resto se ignora vía **_ en los
# constructores, pero filtrar aquí mantiene el payload del front explícito).
SOLVER_PARAMS = {
    "naive": {"n_initial"},
    "beam": {"beam_width", "max_iter", "threshold", "n_initial", "repair_attempts"},
    "self_refine": {"max_iter", "threshold", "repair_attempts"},
    "tot": {"branching", "depth", "keep_top", "threshold", "repair_attempts"},
    "simulated_annealing": {"t0", "alpha", "max_iter", "threshold_utility",
                            "seed", "repair_attempts"},
}

CONFIG_PATH = "configs/default.yaml"


def load_llm_cfg() -> dict:
    with open(ROOT / CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["llm"]


def load_examples() -> list[dict]:
    out = []
    with open(ROOT / "data" / "benchmark.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def lmstudio_alive() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:1234/v1/models", timeout=2):
            return True
    except Exception:
        return False


def solve(payload: dict) -> dict:
    hard = HardConstraint(
        min_len=int(payload["hard"].get("min_len", 1)),
        max_len=int(payload["hard"].get("max_len", 280)),
        required_words=[w for w in payload["hard"].get("required_words", []) if w],
        forbidden_words=[w for w in payload["hard"].get("forbidden_words", []) if w],
        language=payload["hard"].get("language", "es"),
    )
    soft = SoftConstraint(
        tone=payload["soft"].get("tone", "neutral"),
        intent=payload["soft"].get("intent", ""),
    )
    inst = Instance(id="webapp", prompt=payload["prompt"], hard=hard, soft=soft)

    solver_cfg = dict(payload.get("solver", {}))
    kind = solver_cfg.pop("type", "beam")
    allowed = SOLVER_PARAMS.get(kind, set())
    solver_cfg = {k: v for k, v in solver_cfg.items() if k in allowed}
    solver_cfg["type"] = kind

    llm_cfg = load_llm_cfg()
    use_cache = bool(payload.get("use_cache", True))
    gen_llm = LLMClient(model=llm_cfg["generator"],
                        temperature=llm_cfg.get("temperature_gen", 0.9),
                        use_cache=use_cache)
    judge_llm = LLMClient(model=llm_cfg["judge"],
                          temperature=llm_cfg.get("temperature_judge", 0.0),
                          use_cache=use_cache)

    solver = build_solver(solver_cfg, gen_llm, judge_llm)
    t0 = time.time()
    sol = solver.solve(inst)
    latency = time.time() - t0

    return {
        "text": sol.text,
        "hard_ok": sol.hard_ok,
        "soft_scores": sol.soft_scores,
        "utility": sol.utility,
        "violations": sol.violations,
        "iterations": sol.iterations,
        "latency_s": round(latency, 2),
        "llm_calls": gen_llm.stats["calls"] + judge_llm.stats["calls"],
        "solver": kind,
        "model": llm_cfg["generator"],
    }


class Handler(BaseHTTPRequestHandler):

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict | list) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 (nombre fijado por BaseHTTPRequestHandler)
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/examples":
            self._json(200, load_examples())
        elif self.path == "/api/health":
            self._json(200, {"lmstudio": lmstudio_alive(),
                             "model": load_llm_cfg()["generator"]})
        else:
            self._json(404, {"error": "no encontrado"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/solve":
            self._json(404, {"error": "no encontrado"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            self._json(200, solve(payload))
        except Exception as exc:  # noqa: BLE001 — se reporta al front
            traceback.print_exc()
            self._json(500, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[webapp] {self.address_string()} {fmt % args}")


def main() -> None:
    global CONFIG_PATH
    ap = argparse.ArgumentParser(description="Demo web del proyecto")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default=CONFIG_PATH)
    args = ap.parse_args()
    CONFIG_PATH = args.config

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Demo lista en  http://localhost:{args.port}")
    print("LM Studio:", "conectado" if lmstudio_alive()
          else "NO detectado — arranca `lms server start --port 1234`")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando servidor.")


if __name__ == "__main__":
    main()
