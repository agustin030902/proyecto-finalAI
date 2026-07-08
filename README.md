# Proyecto Final IA — Generación de Mensajes bajo Restricciones Estructurales

> Proyecto #8 — Inteligencia Artificial 2025/2026


## 1. Resumen ejecutivo

Sistema híbrido **CSP + Búsqueda heurística + LLM local + Simulación estocástica**
que genera mensajes de texto cumpliendo restricciones simultáneas:

- **Restricciones duras (C_h)** — longitud, palabras obligatorias, palabras
  prohibidas, idioma (booleanas, verificables sin LLM).
- **Restricciones blandas (C_s)** — tono, intención comunicativa, coherencia,
  naturalidad (continuas en [0,1], evaluadas por un LLM-as-judge).

La arquitectura combina cinco familias de técnicas vistas en el curso:

| Familia | Implementación en este proyecto |
|---|---|
| **CSP** | Modelado formal P = (X, D, C_h, C_s, f) en [src/problem.py](src/problem.py) |
| **Búsqueda heurística** | Beam Search, Tree of Thoughts, Self-Refine en [solver/](solver/) |
| **Generate-and-test + Repair** | Operador de reparación dirigida en [solver/repair.py](solver/repair.py) |
| **LLM local (LM Studio)** | Cliente agnóstico en [llm/client.py](llm/client.py) |
| **Simulación estocástica** | Simulated Annealing + Monte Carlo en [solver/simulated_annealing.py](solver/simulated_annealing.py), [experiments/monte_carlo.py](experiments/monte_carlo.py) |

---

## 2. Definición formal del problema

P = (X, D, C_h, C_s, f) donde:

- **X** = {x_1, ..., x_k} — tokens / unidades textuales del mensaje.
- **D_i** = vocabulario condicional sobre x_{<i} y la intención (lo provee el LLM).
- **C_h** — restricciones duras (booleanas):
  ```
  c1: L_min ≤ |M| ≤ L_max
  c2: ∀ w ∈ W_req,  w ∈ M
  c3: ∀ w ∈ W_forb, w ∉ M
  c4: lang(M) = idioma_objetivo
  ```
- **C_s** — restricciones blandas (continuas):
  ```
  s_tone, s_intent, s_coherence, s_naturalness ∈ [0, 1]
  ```
- **Función objetivo**:
  ```
  U(M) = 𝟙_{∧Cₕ} · Σⱼ wⱼ · sⱼ(M) − λ · penalty(M)
  ```
- **Meta**: M\* = argmax_M U(M)  sujeto a  C_h(M) = True.

El espacio de búsqueda |V|^|M| es intratable (~10^60 para mensajes cortos),
así que aplicamos búsqueda heurística + simulación.

---

## 3. Componente de SIMULACIÓN ⚙️

El proyecto incluye **dos técnicas de simulación** clásicas estudiadas en IA:

### 3.1. Simulated Annealing — [solver/simulated_annealing.py](solver/simulated_annealing.py)

Modela la generación como un proceso termodinámico simulado:

| Concepto físico | Equivalente en este proyecto |
|---|---|
| Estado del sistema | Un mensaje M |
| Energía E(M) | −U(M) (queremos minimizar energía) |
| Vecino | Mutación textual del LLM (parafraseo, sinónimos) |
| Temperatura T_t | T_0 · α^t (cooling geométrico) |
| Aceptación | Metropolis-Hastings: P(aceptar) = exp(−ΔE / T) si ΔE > 0 |

A **alta temperatura** se aceptan empeoramientos (exploración → escape de óptimos
locales). A **baja temperatura** sólo se aceptan mejoras (explotación → convergencia).

Referencia: Kirkpatrick, Gelatt & Vecchi (1983), *"Optimization by Simulated Annealing"*.

### 3.2. Monte Carlo — [experiments/monte_carlo.py](experiments/monte_carlo.py)

Caracteriza la **distribución estocástica** del resultado. Como el LLM samplea
con temperatura > 0, cada ejecución da un resultado diferente. Mediante N réplicas
independientes con semillas distintas se obtiene:

- Media y desviación típica de la utilidad por instancia.
- Intervalos de confianza al 95% (t-Student).
- Boxplots e histogramas globales.

Esto responde a la pregunta: *¿qué tan estable es nuestro sistema?*

---

## 4. Algoritmo principal (Beam Search + Repair + Self-Refine)

```
ENTRADA:  I (intención), Cₕ, Cₛ, w (pesos), k (ancho beam), T_max
SALIDA:   M* (mejor mensaje encontrado)

1.  Beam ← LLM.generate_candidates(I, C, n=k)
2.  para t = 1, ..., T_max:
3.      Scored ← []
4.      para cada M en Beam:
5.          si validate_hard(M, Cₕ) falla:
6.              M ← repair(M, violations, I)           # búsqueda local LLM-guiada
7.          si validate_hard(M, Cₕ) ok:
8.              soft ← LLM_judge(M, Cₛ)
9.              Scored.append((M, utility(soft, w)))
10.     si max(Scored.utility) ≥ threshold: return argmax
11.     Beam ← top_k(Scored, k) ∪ LLM.expand(top)      # ToT-style
12. return argmax(Scored)
```

**Complejidad**: O(k · T_max · C_LLM) con C_LLM = coste de una llamada al modelo.
Para k=4, T=5 → unas ~100 llamadas por instancia.

---

## 5. Sobre el LLM — análisis técnico

### 5.1. ¿Qué backend usar?

**LM Studio** es la opción principal.
Análisis comparativo:

| Criterio | LM Studio | Ollama | Groq/APIs |
|---|---|---|---|
| Instalación | GUI, súper fácil | CLI sencillo | Sólo API key |
| Cambiar de modelo | 1 click | comando | cambiar string |
| GUI para chatear / depurar | ✅ Sí | ❌ No | ❌ No |
| Endpoint OpenAI-compatible | ✅ localhost:1234/v1 | ❌ propio | ✅ remoto |
| Coste | $0 | $0 | $0 (con cuota) |
| Reproducibilidad offline | ✅ | ✅ | ❌ |
| Compat. macOS / Windows | ✅ ambos | ✅ ambos | ✅ ambos |

**Conclusión:** **LM Studio** es óptimo para este proyecto porque (a) tiene
GUI para demostrar el sistema en vivo, (b) cambiar modelos es trivial — útil para
el estudio comparativo, (c) cero coste, cero dependencias de red.

### 5.2. ¿Necesitamos un modelo grande o uno pequeño basta?

**Esta es la pregunta de investigación clave del proyecto.** El módulo
[experiments/model_comparison.py](experiments/model_comparison.py) la responde
empíricamente ejecutando el mismo solver con varios modelos:

| Modelo | Parámetros | RAM (Q4_K_M) | Velocidad | Calidad esperada |
|---|---|---|---|---|
| Llama 3.2 **3B** Instruct | 3.2 B | ~2.5 GB | Rápido | Buen punto medio |
| Qwen3 **8B** | 8.2 B | ~5.5 GB | Medio | Excelente seguimiento de instrucciones |

**Hipótesis a contrastar:**
- H1: A mayor tamaño, mayor HCR (tasa de cumplimiento de restricciones duras).
- H2: La utilidad blanda (tono, intención) satura alrededor de los 3B.
- H3: Para restricciones muy estrictas (hard_*), los modelos pequeños necesitan
  más iteraciones de reparación.

Los gráficos `experiments/results/model_comparison/fig_size_vs_utility.png` y
`fig_latency_vs_utility.png` permiten visualizar el resultado y argumentar
en la memoria.

---

## 6. Instalación

### 6.1. macOS (backend usado en los experimentos: LM Studio)

```bash
# 1. LM Studio
brew install --cask lm-studio    # o descargar desde https://lmstudio.ai/

# 2. Descargar los modelos usados en los experimentos:
#    - GUI: pestaña "Discover" → "Llama 3.2 3B Instruct" (y 1B / Qwen3 8B
#      para la comparativa de modelos) → Download.
#    - CLI: lms get <modelo>

# 3. Arrancar el servidor (GUI: pestaña "Developer" → Start Server, o CLI):
~/.lmstudio/bin/lms server start --port 1234

# 4. Entorno Python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 5. Probar
python -m src.main --instance data/example.json
```

> Alternativa con Ollama: `brew install ollama && ollama serve`, descargar con
> `ollama pull llama3.2:3b`, y usar los identificadores `ollama/...` en los
> YAML de `configs/`. La capa LiteLLM soporta ambos backends sin tocar código.

### 6.2. Windows

```powershell
# 1. LM Studio
#    Descargar el instalador .exe desde https://lmstudio.ai/ y ejecutarlo.

# 2. Dentro de LM Studio:
#    - Pestaña "Discover" → buscar "Llama 3.2 3B Instruct" → Download.
#    - Pestaña "Developer" → seleccionar el modelo → "Start Server".

# 3. Entorno Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 4. (Opcional) Variables de entorno si LM Studio escucha en otro host
$env:LMSTUDIO_HOST = "http://localhost:1234/v1"

# 5. Probar
python -m src.main --instance data/example.json
```

> **Nota Windows:** si el proyecto vive en una ruta larga (p.ej. dentro de OneDrive),
> Windows puede dar error al instalar `litellm` (problema de paths > 260 chars).
> Solución: crear el venv en una ruta corta, p.ej. `C:\venvs\pfi`, y referenciarlo
> desde el proyecto:
> ```powershell
> python -m venv C:\venvs\pfi
> C:\venvs\pfi\Scripts\Activate.ps1
> pip install -r requirements.txt
> ```

---

## 7. Estructura del proyecto

```
proyecto-final-ia/
├── README.md                       ← este archivo
├── requirements.txt
├── .env.example                    ← variables opcionales (LMSTUDIO_HOST, etc.)
├── configs/
│   ├── default.yaml                ← config por defecto (LM Studio + Beam)
│   ├── experiments.yaml            ← estudio comparativo de SOLVERS
│   └── model_comparison.yaml       ← estudio comparativo de MODELOS
├── src/
│   ├── problem.py                  ← Instance, HardConstraint, SoftConstraint, Solution
│   ├── main.py                     ← CLI principal
│   └── utils/
│       ├── logging.py
│       └── cache.py                ← caché diskcache para reproducibilidad
├── llm/
│   ├── client.py                   ← wrapper LiteLLM (LM Studio + Ollama + APIs)
│   ├── prompts.py                  ← plantillas: gen, repair, judge, refine, ToT
│   └── judge.py                    ← LLM-as-judge para C_s
├── solver/
│   ├── base.py                     ← interfaz común
│   ├── naive.py                    ← baselines (zero-shot, generate-and-test)
│   ├── beam_search.py              ← Beam Search + Repair + ToT-expansion ★
│   ├── self_refine.py              ← Self-Refine (k=1 con crítica)
│   ├── tot.py                      ← Tree of Thoughts (depth, branching)
│   ├── simulated_annealing.py      ← SA — el componente de SIMULACIÓN ⚙️
│   └── repair.py                   ← operador de reparación LLM-guiado
├── validation/
│   ├── hard.py                     ← validador determinista (regex con \b)
│   ├── soft.py                     ← re-exporta judge
│   └── metrics.py                  ← HCR, SCS, U_total, DivIndex, aggregate
├── webapp/
│   ├── server.py                   ← demo web (HTTP stdlib, sin dependencias)
│   └── index.html                  ← interfaz para jugar con el sistema
├── experiments/
│   ├── run_benchmark.py            ← benchmark comparativo de solvers
│   ├── monte_carlo.py              ← simulación MC: distribución de U(M)
│   ├── model_comparison.py         ← responde "¿modelo grande o pequeño?"
│   ├── analyze.py                  ← Wilcoxon + gráficos del informe
│   └── results/                    ← outputs (CSVs, PNGs, logs)
├── data/
│   ├── benchmark.jsonl             ← 30 instancias semilla (10 easy/med/hard)
│   ├── benchmark_full.jsonl        ← 150 instancias (generadas por script)
│   ├── example.json                ← instancia única de prueba
│   ├── generate_dataset.py         ← expande las 30 semillas a 150
│   └── tones/                      ← ejemplos few-shot por tono
└── tests/
    ├── test_validation.py
    ├── test_solver.py
    ├── test_simulated_annealing.py
    ├── test_lmstudio.py
    └── test_llm_client.py
```

---

## 8. Uso

### 8.1. Resolver una única instancia

```bash
python -m src.main --config configs/default.yaml --instance data/example.json
```

Salida JSON con el mensaje generado, la utilidad, los scores blandos y las
violaciones (si las hay).

### 8.2. Benchmark comparativo de solvers

Ejecuta las 11 configuraciones (naive, generate-and-test, beam k=2/4/8, la
ablación de repair con 0/1 intentos, self-refine, beam con repair completo, ToT,
**simulated annealing**) sobre las 30 instancias (1 semilla con caché; la
variabilidad entre ejecuciones se mide aparte con Monte Carlo):

```bash
python -m experiments.run_benchmark --config configs/experiments.yaml
python -m experiments.analyze
```

Genera:
- `experiments/results/<config>__solutions.jsonl` — todas las soluciones.
- `experiments/results/summary.csv` — tabla agregada.
- `experiments/results/wilcoxon.csv` — significancia estadística.
- 3 gráficos PNG para la memoria.

### 8.3. Monte Carlo (componente de simulación)

```bash
python -m experiments.monte_carlo --instances data/benchmark_mc.jsonl \
    --n-trials 15 --limit 6
```

Genera distribuciones de utilidad por instancia, IC al 95%, boxplots e histogramas.

### 8.4. Comparativa de modelos (¿grande o pequeño?)

```bash
# Para cada modelo (LM Studio lo carga automáticamente, JIT):
python -m experiments.model_comparison --model small_3b
python -m experiments.model_comparison --model large_8b

# Análisis final + gráficos:
python -m experiments.model_comparison --analyze
```

### 8.5. Tests (sin necesidad de LLM)

```bash
pytest tests/ -v
```

### 8.6. Demo web interactiva

Interfaz para probar el sistema a mano: definir restricciones, elegir solver
(con sus hiperparámetros) y ver el mensaje generado con su utilidad, el
checklist de restricciones duras y las puntuaciones del judge. Solo usa la
librería estándar de Python — no requiere dependencias extra.

```bash
# 1) Arrancar LM Studio (si no está ya corriendo)
lms server start --port 1234

# 2) ¿La demo ya está levantada? Si responde JSON, ya está arriba
curl http://localhost:8000/api/health

# 3a) Si ya corre → solo abrir el navegador
open http://localhost:8000

# 3b) Si NO corre → levantarla desde la raíz del proyecto
python -m webapp.server            # → http://localhost:8000
```

> **Si da `OSError: [Errno 48] Address already in use`**: la demo ya está
> corriendo de una sesión anterior (no se puede levantar dos veces en el mismo
> puerto). Basta con abrir http://localhost:8000. Para apagar la que quedó de
> fondo:
>
> ```bash
> lsof -nP -iTCP:8000 -sTCP:LISTEN   # muestra el PID del proceso
> kill <PID>
> ```
>
> O levantarla en otro puerto: `python -m webapp.server --port 8001`.
> Para cerrarla cuando corre en la terminal: `Ctrl+C`.

Incluye las 30 instancias del benchmark como ejemplos precargados y un
historial de la sesión para comparar solvers sobre la misma instancia.

---

## 9. Métricas y estrategia experimental

### Dataset

30 instancias semilla balanceadas en 3 niveles de dificultad:
- **easy_*** — 2-3 restricciones simples.
- **medium_*** — 4-5 duras + 2 blandas.
- **hard_*** — 6+ duras + 4 blandas (palabras prohibidas exigentes).

Se expanden a 150 mediante `data/generate_dataset.py` perturbando longitudes y
pesos para tener significancia estadística.

### Métricas

| Métrica | Definición |
|---|---|
| **HCR** | Hard Constraint Rate: % de instancias con C_h satisfechas |
| **SCS** | Soft Constraint Score: media de scores blandos |
| **U_total** | Utilidad global (vale 0 si C_h falla) |
| **DivIndex** | Diversidad (1 − Jaccard medio de tokens) |
| **avg_iter** | Iteraciones medias hasta convergencia |
| **latency_s** | Segundos por instancia |

### Tests estadísticos

`experiments/analyze.py` aplica **Wilcoxon signed-rank** pareado entre todas las
parejas de configuraciones para argumentar significancia en la memoria.

---

## 10. Reproducibilidad

- **Caché de LLM**: todas las llamadas se cachean en `.cache/llm/` con
  diskcache. Misma entrada → misma salida → resultados idénticos entre runs.
- **Semillas**: SA usa `random.Random(seed=42)` explícitamente. El benchmark
  usa 1 semilla con caché; la variabilidad entre ejecuciones se caracteriza
  con el estudio Monte Carlo (15 réplicas × 6 instancias, sin caché).
- **Versiones**: `requirements.txt` fija mínimos. Python 3.10+.
- **Subiendo `.cache/llm/`** al repo, cualquiera puede reproducir los
  experimentos offline sin tener el modelo cargado.

---

## 11. Decisiones de diseño y limitaciones

| Decisión | Motivo |
|---|---|
| LiteLLM como capa de abstracción | Cambiar LM Studio ↔ Ollama ↔ Groq sin tocar código |
| LLM-as-judge en lugar de clasificador entrenado | Sin datos etiquetados; el judge se ajusta a cualquier tono |
| Validación dura con regex `\b...\b` | Evita falsos positivos (`gracias` ≠ `desgraciado`) |
| Caché compartida gen/judge | Reproducibilidad y ahorro en runs repetidos |
| Dataset propio en vez de benchmark estándar | No existe un benchmark público para CSP textual + LLM |

**Limitaciones conocidas:**
- El LLM-as-judge introduce sesgo: si el modelo es pequeño, el juicio también es
  menos fiable. Por eso el judge usa temperature=0 y caché agresiva.
- Las restricciones semánticas profundas (p.ej. "no contradicciones con un
  documento previo") quedan fuera de scope.

---

## 12. Licencia

MIT.

---

## 13. Referencias

- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). *Optimization by simulated annealing.* Science, 220(4598).
- Madaan, A. et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback.* NeurIPS.
- Yao, S. et al. (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* NeurIPS.
- Russell, S. & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach.* Capítulos sobre CSP y búsqueda local.
