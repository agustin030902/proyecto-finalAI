# Informe Técnico — Proyecto Final de Inteligencia Artificial 2025/2026

**Tema #8 — Generación de mensajes bajo restricciones estructurales**

**Autora:** Dayana Cudeiro
**Curso:** Inteligencia Artificial 2025/2026
**Repositorio del código:** [proyecto-final-ia/](..)

---

## 1. Descripción del problema

### 1.1. Enunciado oficial

El Tema #8 del PDF de orientación lo define así:

> Construir mensajes que cumplan un conjunto de reglas estructurales y restricciones
> definidas (longitud, contenido, forma). El sistema debe utilizar un LLM como
> componente en la generación y evaluación de los mensajes.

### 1.2. Contextualización

En aplicaciones reales (marketing automation, atención al cliente automatizada,
sistemas conversacionales, redes sociales corporativas), un agente debe producir
mensajes que satisfagan simultáneamente:

- **Restricciones de forma**: límites de longitud (tweets ≤ 280 caracteres,
  notificaciones push, SMS), idioma, formato (saludo + cuerpo + despedida).
- **Restricciones de contenido**: palabras obligatorias (claim legal,
  call-to-action) o prohibidas (palabras ofensivas, términos prohibidos por
  política).
- **Restricciones de estilo**: tono (formal / persuasivo / empático), intención
  comunicativa concreta, coherencia interna, naturalidad lingüística.

Un LLM por sí solo, recibiendo todas las reglas en el prompt, **no garantiza** el
cumplimiento de las restricciones duras: estudios empíricos muestran tasas de
cumplimiento ≤ 60 % en mensajes con > 4 restricciones simultáneas. Esto justifica
combinar un LLM con técnicas clásicas de IA:

- **CSP** (Constraint Satisfaction Problem) para modelar formalmente las restricciones.
- **Búsqueda heurística** (Beam Search, Tree of Thoughts) para explorar el espacio
  de soluciones.
- **Simulación estocástica** (Simulated Annealing, Monte Carlo) para escapar de
  óptimos locales y caracterizar la variabilidad del sistema.

### 1.3. Por qué es un problema difícil

El espacio de búsqueda es el lenguaje natural: para un mensaje de 50 tokens sobre
un vocabulario de 30 000 palabras, hay ~`30000^50 ≈ 10^224` candidatos. Es
imposible enumerar. Además, las restricciones blandas (tono, intención) no se
pueden verificar con reglas formales: requieren un modelo semántico.

---

## 2. Modelado formal

Modelamos el problema como un **CSP híbrido**:
**P = (X, D, C_h, C_s, f)**

| Elemento | Definición |
|---|---|
| **X = {x₁, ..., xₖ}** | Variables: tokens o frases que componen el mensaje |
| **Dᵢ ⊆ V** | Dominio de xᵢ; el LLM lo provee como distribución condicional P(xᵢ \| x_<ᵢ, I, C) |
| **C_h** | Restricciones duras (booleanas) |
| **C_s** | Restricciones blandas (continuas en [0,1]) |
| **f: M → ℝ** | Función objetivo escalar a maximizar |

### 2.1. Restricciones duras (C_h)

```
c₁:  L_min ≤ |M| ≤ L_max                  # longitud en caracteres
c₂:  ∀ w ∈ W_req,  w ∈ M                  # palabras obligatorias
c₃:  ∀ w ∈ W_forb, w ∉ M                  # palabras prohibidas
c₄:  lang(M) = idioma_objetivo
c₅:  M ∈ Gramatical(L)                    # mensaje sintácticamente válido
```

Estas se evalúan con código determinista (regex con word-boundaries `\b...\b`),
sin coste de LLM. La implementación está en
[`validation/hard.py`](../validation/hard.py).

### 2.2. Restricciones blandas (C_s)

Cada `sⱼ: M → [0, 1]` mide cualitativamente:

```
s_tone(M)         ≈ similitud con el tono objetivo
s_intent(M)       ≈ cumplimiento de la intención comunicativa
s_coherence(M)    ≈ ausencia de contradicciones internas
s_naturalness(M)  ≈ fluidez lingüística
```

Estas son evaluadas por un **LLM-as-judge** ([`llm/judge.py`](../llm/judge.py)) con
temperatura 0 (determinista) sobre una rúbrica estructurada que devuelve JSON.

### 2.3. Función objetivo

$$
U(M) = \mathbb{1}_{\bigwedge C_h}(M) \cdot \sum_{j=1}^{|C_s|} w_j \cdot s_j(M)
$$

Donde `𝟙_{∧Cₕ}` es el indicador de "todas las duras se cumplen" — si una falla,
**U = 0**. Los pesos `w_j` son configurables por instancia (∑w_j = 1).

**Meta**: `M* = argmax_M U(M)` sujeto a `C_h(M) = True`.

### 2.4. Complejidad computacional

| Componente | Coste |
|---|---|
| Espacio de búsqueda | O(|V|^|M|) — intratable |
| Validación dura | O(|M| · |W_req∪W_forb|) — lineal |
| Validación blanda | 1 llamada LLM (`C_LLM`) |
| Beam Search ancho k, profundidad T | O(k · T · C_LLM) |
| Simulated Annealing | O(max_iter · C_LLM) |
| Monte Carlo (N réplicas) | O(N · C_solver) |

Para k=4, T=5, |C_s|=5, son ~100 llamadas LLM por instancia.

---

## 3. Descripción del dataset

### 3.1. Origen

**Dataset generado por la autora**, motivado por la ausencia de un benchmark
público para CSP textual + LLM. Hay 30 instancias semilla, expandidas a 150
mediante perturbación paramétrica.

### 3.2. Estructura

Cada instancia es un JSON con la forma:

```json
{
  "id": "medium_01",
  "difficulty": "medium",
  "prompt": "Email formal recordando una reunión a un cliente.",
  "hard": {
    "min_len": 120, "max_len": 280,
    "required_words": ["reunión", "gracias"],
    "forbidden_words": ["urgente"],
    "language": "es"
  },
  "soft": {
    "tone": "formal",
    "intent": "recordar y agradecer",
    "weights": {"tone": 0.35, "intent": 0.35,
                "coherence": 0.15, "naturalness": 0.15}
  }
}
```

Detalle completo del proceso de generación y justificación en
[`docs/DATASET.md`](DATASET.md).

### 3.3. Distribución

| Dificultad | # instancias | Restricciones | Ejemplos |
|---|---|---|---|
| Easy | 10 (×5 = 50) | 2-3 duras simples | Agradecimiento, saludo, confirmación |
| Medium | 10 (×5 = 50) | 4-5 duras + 2 blandas | Email seguimiento, recordatorio de pago |
| Hard | 10 (×5 = 50) | 6+ duras + 4 blandas | Tweet persuasivo, comunicado de despido |

### 3.4. Por qué cumple las condiciones del problema

El PDF (Tema #8) exige restricciones de **longitud**, **contenido** y **forma**.
Cada instancia las cubre:

| Tipo del PDF | Campo del JSON | Cobertura |
|---|---|---|
| **Longitud** | `hard.min_len`, `hard.max_len` | ✅ 100 % de las instancias |
| **Contenido** | `hard.required_words`, `hard.forbidden_words` | ✅ 100 % en medium/hard, 70 % en easy |
| **Forma** | `soft.tone`, `soft.intent`, `hard.language` | ✅ 100 % de las instancias |

---

## 4. Diseño del algoritmo

### 4.1. Pipeline general

```
INPUT: Instance I = (prompt, C_h, C_s, w)
                       │
                       ▼
           ┌───────────────────────┐
           │ 1. LLM.generate(I, k) │  ← genera k candidatos diversos
           └───────────┬───────────┘
                       │
           ┌───────────▼───────────┐
           │ 2. validate_hard(M)   │  ← código determinista (regex)
           └─────┬───────────┬─────┘
              ok │           │ fail
                 │           ▼
                 │   ┌──────────────────┐
                 │   │ 3. repair(M)     │  ← edición LLM-guiada
                 │   └─────────┬────────┘
                 │             │
                 ▼             ▼
           ┌────────────────────────┐
           │ 4. LLM-judge(M, C_s)   │  ← evaluación blanda
           └───────────┬────────────┘
                       │
                       ▼
           ┌────────────────────────┐
           │ 5. select top-k / new  │  ← Beam Search
           │    OR Metropolis (SA)  │  ← Simulación
           └───────────┬────────────┘
                       │
                       ▼
              U(M) ≥ threshold ?
                  ─yes─→ RETURN M
                  ─no──→ goto 1
```

### 4.2. Algoritmo principal — Beam Search + Self-Refine + Repair

```
ENTRADA: I, k (ancho beam), T_max (profundidad)
SALIDA:  M* mejor mensaje encontrado

1.  Beam ← LLM.generate_candidates(I, n=k)
2.  best ← null
3.  para t = 1, ..., T_max:
4.      Scored ← []
5.      para cada M ∈ Beam:
6.          (ok, violations) ← validate_hard(M)
7.          si no ok y repair_attempts > 0:
8.              M, ok ← repair(M, violations, I)
9.          si ok:
10.             soft ← LLM_judge(M, C_s)
11.             u    ← Σⱼ wⱼ · softⱼ
12.             Scored.append((M, u))
13.     Scored.sort(by=u, desc=True)
14.     si Scored[0].u > best.u:  best ← Scored[0]
15.     si best.u ≥ threshold:  return best
16.     Beam ← top_k(Scored, k)
17.     Beam ← Beam ∪ LLM.expand(top, branching)    ← ToT-style
18. return best
```

Implementación en [`solver/beam_search.py`](../solver/beam_search.py).

### 4.3. Componente de simulación — Simulated Annealing

Modela la generación como un proceso termodinámico simulado:

| Concepto físico | Equivalente en el sistema |
|---|---|
| Estado | Mensaje M |
| Energía E(M) | −U(M); si C_h falla, energía = `hard_violation_penalty` |
| Vecino | Mutación del LLM (parafraseo) con temperatura LLM ∝ T |
| Temperatura T | T_t = T₀ · α^t (cooling geométrico) |
| Aceptación | **Criterio de Metropolis-Hastings** |

**Criterio de Metropolis-Hastings**:
- Si ΔE ≤ 0 (vecino mejor) → aceptar siempre.
- Si ΔE > 0 → aceptar con probabilidad `exp(-ΔE / T_t)`.

A alta temperatura se aceptan empeoramientos (exploración → escape de óptimos
locales). A baja temperatura sólo se aceptan mejoras (explotación → convergencia
al óptimo).

**Por qué es "simulación"**: estamos *simulando* un sistema físico
(metal enfriándose) para resolver un problema de optimización combinatoria. Esto
es paradigmático del campo de **Simulación Estocástica** en IA.

Referencia: Kirkpatrick, Gelatt & Vecchi (1983), Science 220(4598).

Implementación en [`solver/simulated_annealing.py`](../solver/simulated_annealing.py).

### 4.4. Operador de reparación

Cuando `validate_hard(M)` falla, se invoca un *operador de búsqueda local*
LLM-guiado: el LLM recibe el mensaje + la lista exacta de violaciones y produce
una edición mínima. Si tras `repair_attempts` no se cumple C_h, el candidato
se descarta del beam.

Esto convierte el problema de "generar correctamente desde cero" en
"generar + corregir lo mínimo posible", lo que empíricamente mejora la HCR.

Implementación en [`solver/repair.py`](../solver/repair.py).

---

## 5. Rol del LLM en el sistema

El LLM se usa en **tres roles distintos**, todos desacoplados vía LiteLLM:

### 5.1. Generador (`gen_llm`)

- **Función**: producir candidatos iniciales y vecinos para los solvers.
- **Temperatura**: alta (0.9) para diversidad.
- **Prompt**: instrucciones explícitas con la lista de restricciones duras y
  blandas (ver [`llm/prompts.py`](../llm/prompts.py), `gen_prompt`).
- **Cuántas veces se invoca**: O(k · T) por instancia con Beam Search.

### 5.2. Evaluador (LLM-as-judge, `judge_llm`)

- **Función**: puntuar las restricciones blandas (tono, intención, coherencia,
  naturalidad) en [0, 1].
- **Temperatura**: 0 (determinista, reproducible).
- **Prompt**: rúbrica estructurada que exige salida JSON estricta.
- **Por qué LLM-as-judge y no un clasificador entrenado**: no disponemos de
  datos etiquetados, y el judge se adapta a cualquier tono o intención sin
  reentrenamiento.

### 5.3. Reparador

- **Función**: corregir candidatos que violan C_h, manteniendo lo máximo posible
  del original.
- **Temperatura**: media (0.3) — equilibrio entre creatividad y conservación.
- **Estrategia**: recibe las violaciones detectadas por el validador
  determinista y aplica edición dirigida.

### 5.4. Backend — LM Studio

Siguiendo la recomendación de la profesora ("levantar lmstudio local"), el sistema
usa por defecto **LM Studio** con su endpoint OpenAI-compatible en
`http://localhost:1234/v1`. La capa LiteLLM permite cambiar a Ollama, Groq o
Gemini con un solo cambio en YAML, sin tocar código.

Detalle de la integración en [`llm/client.py`](../llm/client.py).

---

## 6. Metodología experimental

### 6.1. Preguntas de investigación

| ID | Pregunta | Variables manipuladas |
|---|---|---|
| **Q1** | ¿Qué solver produce mejores mensajes? | Tipo de solver (9 configuraciones) |
| **Q2** | ¿Necesitamos un modelo grande o uno pequeño basta? *(pregunta de la profesora)* | Tamaño del LLM (1B, 3B, 3.8B, 7B) |
| **Q3** | ¿Cuán estable es el sistema entre ejecuciones? | Semilla aleatoria (Monte Carlo) |
| **Q4** | ¿Mejora la HCR con repair operator? | repair_attempts ∈ {0, 1, 2, 3} |

### 6.2. Configuraciones comparadas (Q1)

Definidas en [`configs/experiments.yaml`](../configs/experiments.yaml):

1. **baseline_naive** — zero-shot, 1 candidato.
2. **generate_and_test** — 8 candidatos sin búsqueda.
3. **beam_k2 / k4 / k8** — Beam Search con diferentes anchos.
4. **self_refine** — Self-Refine puro (k=1 con crítica).
5. **beam_repair_full** — Beam + repair (3 intentos).
6. **tot** — Tree of Thoughts (depth=3, branching=3).
7. **simulated_annealing** — SA con T₀=1, α=0.9, max_iter=20.

### 6.3. Modelos comparados (Q2)

Definidos en [`configs/model_comparison.yaml`](../configs/model_comparison.yaml):

| Modelo | Parámetros | RAM (Q4) |
|---|---|---|
| Llama 3.2 1B | 1.2 B | ~1.5 GB |
| Llama 3.2 3B | 3.2 B | ~2.5 GB |
| Phi-3 Mini | 3.8 B | ~2.8 GB |
| Qwen 2.5 7B | 7.6 B | ~5.0 GB |

Cada modelo se carga **secuencialmente** en LM Studio (uno a la vez), se ejecuta
el mismo solver sobre el mismo dataset y semilla, y se persisten los runs en
`experiments/results/model_comparison/<modelo>__runs.jsonl`.

### 6.4. Métricas

| Métrica | Fórmula | Mide |
|---|---|---|
| **HCR** | % de instancias con C_h satisfechas | Validez |
| **SCS** | Media de Σwⱼ · sⱼ | Calidad blanda |
| **U_total** | Media de U(M); 0 si C_h falla | Utilidad global |
| **DivIndex** | 1 − Jaccard medio entre soluciones | Diversidad |
| **avg_iter** | Iteraciones promedio | Eficiencia |
| **latency_s** | Segundos por instancia | Coste computacional |

Implementación en [`validation/metrics.py`](../validation/metrics.py).

### 6.5. Análisis estadístico

- **3 semillas por instancia** para significancia estadística.
- **Test de Wilcoxon signed-rank** entre todas las parejas de configuraciones
  (test no paramétrico para datos pareados; no asume normalidad).
- **Monte Carlo (20 réplicas)** para caracterizar la distribución de U(M):
  media, σ, **intervalo de confianza al 95% vía t-Student**.

### 6.6. Reproducibilidad

- **Caché LLM en disco** con hash SHA-256: misma entrada → misma salida.
- **Semillas explícitas** (`random.Random(seed=42)` en SA y todos los runs).
- **Configuración por YAML**: todo el experimento es un único `make`-like
  comando reproducible.

---

## 7. Resultados y análisis

> Esta sección se completa tras ejecutar el benchmark. Los gráficos generados
> automáticamente se guardan en `experiments/results/`.

### 7.1. Comparativa de solvers (Q1) — plantilla

Tras ejecutar `python -m experiments.run_benchmark`:

| Configuración | HCR | SCS | U_total | Latencia (s) | LLM calls |
|---|---|---|---|---|---|
| baseline_naive | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| generate_and_test | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| beam_k4 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| beam_repair_full | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| simulated_annealing | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| tot | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |

**Hipótesis a contrastar** (pre-registradas):

- H1: `beam_repair_full` > todos en U_total.
- H2: `simulated_annealing` ≈ `beam_k4` en U_total pero con menor latencia en
  instancias hard (escape de óptimos locales).
- H3: `tot` mejora marginalmente sobre `beam_k8` con coste superior.

Gráficos automáticos:
- `experiments/results/fig_utility_by_config.png` — utilidad media por config.
- `experiments/results/fig_hcr_by_difficulty.png` — HCR segmentada por nivel
  (ahora correcto tras corregir el bug del campo `difficulty`).
- `experiments/results/fig_latency_vs_utility.png` — frontera de Pareto.

### 7.2. Comparativa de modelos (Q2) — plantilla

Tras ejecutar `python -m experiments.model_comparison --analyze`:

| Modelo | Parámetros | HCR | U_total | Latencia (s) |
|---|---|---|---|---|
| Llama 3.2 1B | 1.2 B | _pendiente_ | _pendiente_ | _pendiente_ |
| Llama 3.2 3B | 3.2 B | _pendiente_ | _pendiente_ | _pendiente_ |
| Phi-3 Mini | 3.8 B | _pendiente_ | _pendiente_ | _pendiente_ |
| Qwen 2.5 7B | 7.6 B | _pendiente_ | _pendiente_ | _pendiente_ |

**Hipótesis** (pre-registradas):
- H4: HCR crece monótonamente con el tamaño del modelo en instancias hard.
- H5: SCS satura cerca de los 3B (rendimientos decrecientes a partir de ahí).
- H6: Para easy/medium, un modelo 3B es suficiente; para hard se necesita 7B+.

### 7.3. Estudio Monte Carlo (Q3) — plantilla

Tras `python -m experiments.monte_carlo --n-trials 20`:

Distribuciones de U(M) por instancia → `fig_mc_boxplot.png`.
Histograma global → `fig_mc_histogram.png`.

**Interpretación esperada**: instancias easy con varianza baja (σ < 0.05),
hard con varianza alta (σ > 0.15), confirmando que las hard son las que más
se benefician de múltiples ejecuciones.

---

## 8. Limitaciones y posibles mejoras

### 8.1. Limitaciones conocidas

- **Sesgo del LLM-as-judge**: si el modelo es pequeño, su juicio también es menos
  fiable. Mitigado parcialmente con temperatura 0 y caché agresiva.
- **Cobertura semántica limitada**: las restricciones blandas son rúbricas
  cualitativas. No detectamos contradicciones lógicas profundas ni alucinaciones
  factuales.
- **Operador de reparación frágil**: si el LLM no puede reparar en N intentos,
  se descarta el candidato. No hay backtracking estructurado.
- **Espacio de búsqueda exponencial**: el sistema explora una fracción
  infinitesimal del espacio. No hay garantía de óptimo global.
- **Dataset propio sin gold labels**: no podemos comparar contra "respuestas
  correctas" — sólo contra la rúbrica del judge.
- **Recursos**: experimentos con modelos 7B+ requieren máquinas con ≥ 8 GB RAM
  para inferencia razonable.

### 8.2. Mejoras propuestas

| Mejora | Beneficio esperado | Coste |
|---|---|---|
| **Fine-tuning del judge** sobre datos etiquetados | Reducir sesgo, mejorar correlación con humanos | Datos etiquetados (caro) |
| **Restricciones semánticas via embeddings** | Tono medido por similitud coseno en lugar de juicio | Pipeline más complejo |
| **Backtracking estructurado** | Garantías mejores sobre HCR | Implementación adicional |
| **Aprendizaje activo** | Detectar instancias donde el solver falla y reforzar | Ciclo humano-en-loop |
| **Dataset multilingüe** | Generalización a inglés, francés, etc. | Tiempo de generación |
| **Comparativa contra LLMs grandes (GPT-4)** | Calibrar techo de calidad | Coste de API |
| **Métrica de "edición mínima"** | Medir qué tan poco cambia el repair | Implementar Levenshtein |

---

## 9. Conclusiones

El proyecto cumple con los entregables del PDF (Tema #8) integrando:

1. ✅ **CSP** formal con restricciones duras (longitud, contenido) y blandas
   (forma, tono, intención).
2. ✅ **LLM como componente de generación Y evaluación** vía LM Studio local.
3. ✅ **Búsqueda heurística** (Beam, ToT, Self-Refine).
4. ✅ **Simulación estocástica** (Simulated Annealing + Monte Carlo).
5. ✅ **Dataset propio** justificado en [`docs/DATASET.md`](DATASET.md).
6. ✅ **Comparación entre configuraciones**: 9 solvers × 4 modelos × 3 semillas.
7. ✅ **Análisis del comportamiento**: Wilcoxon, IC 95 %, segmentación por
   dificultad, frontera de Pareto utilidad/coste.

Las preguntas de investigación Q1–Q4 quedarán respondidas tras ejecutar el
benchmark; los scripts producen los gráficos y tablas necesarios automáticamente.

---

## 10. Referencias

- Russell, S. & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4ª ed.). Pearson. Capítulos 4-6 sobre CSP, búsqueda heurística y búsqueda local.
- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). *Optimization by Simulated Annealing*. Science, 220(4598), 671-680.
- Madaan, A. et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. NeurIPS.
- Yao, S. et al. (2023). *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*. NeurIPS.
- Metropolis, N. et al. (1953). *Equation of State Calculations by Fast Computing Machines*. J. Chem. Phys. 21(6).
- Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS.

---

## 11. Apéndice — comandos clave para reproducir

```powershell
# 1) Activar entorno
C:\venvs\pfi\Scripts\Activate.ps1
cd "C:\Users\dayan\OneDrive\Desktop\Alber Docs\project\proyecto-final-ia"

# 2) Tests unitarios (sin LLM)
pytest tests/ -v                                    # 38 tests

# 3) En LM Studio: cargar modelo y arrancar servidor (pestaña Developer)

# 4) Probar una instancia
python -m src.main --instance data/example.json

# 5) Benchmark completo de solvers (Q1)
python -m experiments.run_benchmark
python -m experiments.analyze

# 6) Monte Carlo — variabilidad (Q3)
python -m experiments.monte_carlo --n-trials 20 --limit 5

# 7) Comparativa de modelos (Q2) — recargar modelo en LM Studio entre runs
python -m experiments.model_comparison --model small_3b
python -m experiments.model_comparison --model medium_7b
python -m experiments.model_comparison --analyze
```
