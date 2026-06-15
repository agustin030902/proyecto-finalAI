# Proyecto Final IA — Generación de Mensajes bajo Restricciones Estructurales

> Proyecto #8 — Inteligencia Artificial 2025/2026
> Autora: Dayana Cudeiro

📄 **Entregables:**
- Código fuente — este repositorio.
- **[Informe técnico — `docs/INFORME_TECNICO.md`](docs/INFORME_TECNICO.md)**
- **[Descripción del dataset — `docs/DATASET.md`](docs/DATASET.md)**

---

## 0. Cumplimiento del PDF de orientación

Mapeo directo de cada requisito del PDF a su ubicación en el proyecto:

### Código fuente (entregable 1)

| Requisito del PDF | Ubicación |
|---|---|
| Dataset | [`data/benchmark.jsonl`](data/benchmark.jsonl), [`data/benchmark_full.jsonl`](data/benchmark_full.jsonl) (150), [`data/generate_dataset.py`](data/generate_dataset.py) |
| Implementación completa del sistema | [`src/`](src/), [`llm/`](llm/), [`solver/`](solver/), [`validation/`](validation/), [`experiments/`](experiments/) |
| Instrucciones de ejecución | §6 y §8 de este README |
| Configuración del uso del LLM | [`configs/`](configs/), §5 de este README, [`llm/client.py`](llm/client.py) |

### Informe técnico (entregable 2)

Todo en [`docs/INFORME_TECNICO.md`](docs/INFORME_TECNICO.md):

| Requisito del PDF | Sección del informe |
|---|---|
| Descripción del problema | §1 |
| Modelado formal | §2 |
| Descripción del dataset + justificación | §3 + [`docs/DATASET.md`](docs/DATASET.md) |
| Diseño del algoritmo | §4 |
| Rol del LLM en el sistema | §5 |
| Metodología experimental | §6 |
| Resultados y análisis | §7 |
| Limitaciones y mejoras | §8 |

### Diseño experimental (página 2 del PDF)

| Requisito del PDF | Implementación |
|---|---|
| Conjunto de instancias de prueba (generadas) | 30 semillas + 150 variantes en [`data/`](data/), proceso descrito en [`docs/DATASET.md`](docs/DATASET.md) |
| Comparación entre configuraciones / variantes | 9 solvers en [`configs/experiments.yaml`](configs/experiments.yaml) + 4 modelos en [`configs/model_comparison.yaml`](configs/model_comparison.yaml) |
| Análisis del comportamiento del sistema | [`experiments/analyze.py`](experiments/analyze.py) (Wilcoxon), [`experiments/monte_carlo.py`](experiments/monte_carlo.py) (IC 95%), [`experiments/model_comparison.py`](experiments/model_comparison.py) |

### Indicaciones específicas de la profesora (WhatsApp)

| Indicación | Implementación |
|---|---|
| "levantar lmstudio local" | [`llm/client.py`](llm/client.py) detecta `lm_studio/` y conecta a `localhost:1234/v1` |
| "utilizar otros modelos de lenguaje" | [`configs/model_comparison.yaml`](configs/model_comparison.yaml) lista 4 modelos (1B, 3B, 3.8B, 7B) |
| "analizar si necesita modelo grande o pequeño" | [`experiments/model_comparison.py`](experiments/model_comparison.py) responde Q2 con gráficos `fig_size_vs_utility.png` |

### Componente de simulación (indicación adicional)

| Aspecto | Implementación |
|---|---|
| Simulated Annealing (Metropolis-Hastings + cooling) | [`solver/simulated_annealing.py`](solver/simulated_annealing.py) |
| Monte Carlo (caracterización de distribución) | [`experiments/monte_carlo.py`](experiments/monte_carlo.py) |

---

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

Siguiendo la recomendación de la profesora, **LM Studio** es la opción principal.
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

**Conclusión:** **LM Studio** es óptimo para defender el proyecto porque (a) tiene
GUI para mostrar al profesor en vivo, (b) cambiar modelos es trivial — útil para
el estudio comparativo, (c) cero coste, cero dependencias de red.

### 5.2. ¿Necesitamos un modelo grande o uno pequeño basta?

**Esta es la pregunta de investigación clave del proyecto.** El módulo
[experiments/model_comparison.py](experiments/model_comparison.py) la responde
empíricamente ejecutando el mismo solver con varios modelos:

| Modelo | Parámetros | RAM (Q4) | Velocidad | Calidad esperada |
|---|---|---|---|---|
| Llama 3.2 **1B** | 1.2 B | ~1.5 GB | Muy rápido | Suficiente para tareas fáciles |
| Llama 3.2 **3B** | 3.2 B | ~2.5 GB | Rápido | Buen punto medio |
| Phi-3 Mini | 3.8 B | ~2.8 GB | Rápido | Fuerte en razonamiento |
| Qwen 2.5 **7B** | 7.6 B | ~5.0 GB | Medio | Excelente seguimiento de instrucciones |
| Mistral 7B | 7.2 B | ~5.0 GB | Medio | Bueno (algo antiguo) |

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

### 6.1. macOS

```bash
# 1. LM Studio
#    Descargar desde https://lmstudio.ai/ y arrastrar a /Applications.

# 2. Dentro de LM Studio:
#    - Pestaña "Discover" → buscar "Llama 3.2 3B Instruct" → Download.
#    - Pestaña "Developer" → seleccionar el modelo → "Start Server".
#    - Verificar que escucha en http://localhost:1234.

# 3. Entorno Python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 4. Probar
python -m src.main --instance data/example.json
```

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

Ejecuta los 9 solvers (naive, generate-and-test, beam k=2/4/8, self-refine,
beam con repair, ToT, **simulated annealing**) sobre las 30 instancias × 3 semillas:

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
python -m experiments.monte_carlo --n-trials 20 --limit 5
```

Genera distribuciones de utilidad por instancia, IC al 95%, boxplots e histogramas.

### 8.4. Comparativa de modelos (la pregunta de la profesora)

```bash
# Para cada modelo: cargarlo en LM Studio y luego:
python -m experiments.model_comparison --model tiny_1b
python -m experiments.model_comparison --model small_3b
python -m experiments.model_comparison --model medium_7b

# Análisis final + gráficos:
python -m experiments.model_comparison --analyze
```

### 8.5. Tests (sin necesidad de LLM)

```bash
pytest tests/ -v
```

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
  ejecuta 3 semillas por instancia para significancia.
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
# proyecto-finalAI
