# Informe Técnico — Proyecto Final de Inteligencia Artificial 2025/2026

**Tema #8 — Generación de mensajes bajo restricciones estructurales**

**Autor:** Agustin A. Carbajal Romero
**Curso:** Inteligencia Artificial 2025/2026
**Repositorio del código:** [proyecto-final-ia/](https://github.com/agustin030902/proyecto-finalAI)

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

**Dataset generado por el autor**, motivado por la ausencia de un benchmark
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

## 6. Metodología experimental

### 6.1. Preguntas de investigación

| ID | Pregunta | Variables manipuladas |
|---|---|---|
| **Q1** | ¿Qué solver produce mejores mensajes? | Tipo de solver (9 configuraciones) |
| **Q2** | ¿Necesitamos un modelo grande o uno pequeño basta? | Tamaño del LLM (3B vs 8B) |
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

| Modelo | Parámetros | RAM (Q4_K_M) |
|---|---|---|
| Llama 3.2 3B Instruct | 3.2 B | ~2.5 GB |
| Qwen3 8B | 8.2 B | ~5.5 GB |

Se eligieron dos tamaños representativos de la gama que corre en un portátil:
un modelo "pequeño" (3B, el mismo usado en Q1) y uno ~2.5× más grande (8B).

Cada modelo se carga **secuencialmente** en LM Studio (uno a la vez), se ejecuta
el mismo solver (Beam k=4, repair=2) sobre el mismo dataset y semilla, y se
persisten los runs en `experiments/results/model_comparison/<modelo>__runs.jsonl`.
Para este estudio la **caché LLM se desactiva** (`use_cache: false`): la latencia
por modelo es una métrica del estudio y la caché la distorsionaría.

Nota sobre Qwen3 8B: es un modelo *razonador* (genera `reasoning_content` antes
de la respuesta), lo que consumía todo el presupuesto de `max_tokens` y devolvía
respuestas vacías. Se corre con el soft-switch ` /no_think` (vía `prompt_suffix`
en el YAML) para desactivar el razonamiento y hacer la comparación justa.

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

- **Q1: 1 semilla × 30 instancias con caché LLM** — las 30 instancias actúan
  como muestras pareadas entre configuraciones; la variabilidad entre
  ejecuciones se caracteriza por separado en Q3.
- **Test de Wilcoxon signed-rank** entre todas las parejas de configuraciones
  (test no paramétrico para datos pareados; no asume normalidad), sobre las
  utilidades por instancia.
- **Q3: Monte Carlo (15 réplicas × 6 instancias estratificadas)** sin caché en
  el generador, para caracterizar la distribución de U(M): media, σ y HCR por
  instancia.

### 6.6. Reproducibilidad

- **Caché LLM en disco** con hash SHA-256: misma entrada → misma salida.
- **Semillas explícitas** (`random.Random(seed=42)` en SA y todos los runs).
- **Configuración por YAML**: todo el experimento es un único `make`-like
  comando reproducible.

---

## 7. Resultados y análisis

Resultados de la ejecución completa del benchmark (6-jul-2026) sobre el Mac del
autor, con LM Studio como backend de inferencia local. Datos crudos en
`experiments/results/` (un `__solutions.jsonl` y un `__metrics.json` por
configuración, más `summary.csv` y `wilcoxon.csv`).

### 7.1. Comparativa de solvers (Q1)

11 configuraciones × 30 instancias, generador y judge = Llama 3.2 3B
(`python -m experiments.run_benchmark` + `python -m experiments.analyze`):

| Configuración | HCR | SCS | U_total | avg_iter | LLM calls (cache hits) |
|---|---|---|---|---|---|
| baseline_naive | 3.3 % | 0.925 | 0.030 | 1.0 | 31 (0) |
| generate_and_test | 10.0 % | 0.867 | 0.090 | 1.0 | 67 (0) |
| beam_k4_norepair | 16.7 % | 0.840 | 0.145 | 4.5 | 147 (119) |
| beam_k4_repair1 | 70.0 % | 0.887 | 0.637 | 2.4 | 686 (637) |
| beam_k2 | 76.7 % | 0.867 | 0.686 | 2.1 | 510 (234) |
| beam_k4 | 83.3 % | 0.903 | 0.763 | 1.8 | 1 143 (533) |
| beam_k8 | 83.3 % | 0.912 | 0.763 | 1.7 | 2 333 (1 148) |
| self_refine | 86.7 % | 0.883 | 0.779 | 2.3 | 2 533 (1 209) |
| beam_repair_full | 86.7 % | 0.901 | 0.790 | 1.7 | 3 281 (1 880) |
| simulated_annealing | 93.3 % | 0.893 | **0.842** | 6.9 | 4 426 (2 027) |
| tot | **96.7 %** | 0.885 | **0.874** | 1.3 | 3 764 (1 895) |

**Lecturas principales:**

- El **baseline zero-shot es casi inútil bajo restricciones duras** (HCR 3 %):
  el LLM produce texto de buena calidad blanda (SCS 0.925) pero viola casi
  siempre alguna restricción dura (longitud, contenido obligatorio). Esto
  justifica todo el andamiaje de búsqueda: el problema no es la fluidez sino la
  *satisfacción de restricciones*.
- **Segmentado por dificultad** (`fig_hcr_by_difficulty.png`): en instancias
  *hard* el baseline resuelve 0/10 y `beam_k4` 5/10, mientras
  `simulated_annealing` resuelve 10/10 y `tot` 9/10. La búsqueda estocástica es
  la que marca la diferencia justamente donde el espacio factible es estrecho.
- **Wilcoxon** (`wilcoxon.csv`): todas las configuraciones de búsqueda superan
  al baseline con p < 10⁻⁴. Dentro del grupo puntero (tot, SA,
  beam_repair_full, self_refine, beam_k4/k8) **las diferencias no son
  estadísticamente significativas** (p.ej. tot vs SA p = 0.47; tot vs
  beam_repair_full p = 0.43): con 30 instancias, los mejores solvers empatan
  en utilidad y se distinguen sobre todo por HCR en hard y por coste.

**Contraste de hipótesis pre-registradas:**

- **H1** (`beam_repair_full` > todos en U_total): **refutada** — `tot` (0.874)
  y `simulated_annealing` (0.842) lo superan en media (0.790), aunque la
  diferencia no alcanza significancia (p = 0.43 y p = 0.72).
- **H2** (SA ≈ beam_k4 en U_total, con ventaja en hard): **confirmada a
  medias** — en utilidad son indistinguibles (p = 0.65), y en hard SA logra
  HCR 100 % frente al 50 % de beam_k4 (escape de óptimos locales). Pero la
  ventaja no es de *coste*: SA usa ~4× más llamadas LLM (4 426 vs 1 143).
- **H3** (`tot` mejora marginalmente sobre `beam_k8` con coste superior):
  **confirmada** — +0.112 de utilidad media (no significativo, p = 0.49) a
  cambio de ~60 % más llamadas LLM.

**Q4 — ablación del operador de reparación** (beam k=4 fijo, variando
`repair_attempts`): 0 intentos → HCR 16.7 %; 1 intento → 70.0 %; 2 intentos →
83.3 %; 3 intentos → 86.7 %. El primer intento de reparación es el que más
aporta (+53 pts de HCR); después hay rendimientos decrecientes. **El repair es
el componente individual más importante del sistema**: sin él, el beam search
apenas mejora al generate-and-test.

**Nota metodológica sobre latencia:** en Q1 la caché LLM compartida entre
configuraciones hace que las medidas de latencia de las configs ejecutadas más
tarde estén subestimadas (muchas llamadas resueltas a ~0 s desde caché). Por eso
la tabla reporta `llm_calls` y `cache_hits` como proxy de coste computacional, y
la latencia real por instancia se mide en Q2 y Q3, que corren sin caché.

Gráficos:
- `experiments/results/fig_utility_by_config.png` — utilidad media por config.
- `experiments/results/fig_hcr_by_difficulty.png` — HCR segmentada por nivel.
- `experiments/results/fig_latency_vs_utility.png` — frontera coste/utilidad.

### 7.2. Comparativa de modelos (Q2)

Mismo solver (Beam k=4, repair=2), mismas 30 instancias, misma semilla,
**sin caché** (la latencia es métrica del estudio). Cada modelo actúa como
generador *y* como judge, igual que en producción con un único modelo cargado
(`python -m experiments.model_comparison --analyze`):

| Modelo | Parámetros | HCR | SCS | U media ± σ | Latencia (s/inst) | avg_iter |
|---|---|---|---|---|---|---|
| Llama 3.2 3B | 3.2 B | 90.0 % | 0.904 | 0.822 ± 0.281 | 7.6 | 1.83 |
| Qwen3 8B | 8.2 B | 93.3 % | 1.000 | 0.933 ± 0.254 | 17.3 | 1.33 |

Segmentado por dificultad: **ambos modelos resuelven 10/10 de las easy y
10/10 de las medium**; en hard, el 3B resuelve 7/10 (14.5 s/inst) y el 8B
8/10 (32.0 s/inst).

**Contraste de hipótesis pre-registradas:**

- **H4** (HCR crece con el tamaño en hard): **consistente pero débil** —
  7/10 → 8/10 en hard. Una sola instancia de diferencia no permite afirmar
  una tendencia.
- **H5** (la calidad blanda satura ~3B): **no concluyente** — el SCS sube de
  0.904 a 1.000, pero con una salvedad importante: en este estudio cada modelo
  se auto-evalúa (es su propio judge), y un SCS perfecto puede reflejar en
  parte indulgencia del juez más grande con sus propios textos, no solo mejor
  calidad. Separar generador y judge queda como trabajo futuro (§8.2).
- **H6** (easy/medium basta 3B; hard necesita 7B+): **refutada en su segunda
  parte** — para easy/medium el 3B es plenamente suficiente (100 % HCR), y en
  hard el 8B solo gana una instancia pagando 2.2× la latencia. Lo que marca la
  diferencia en hard no es el tamaño del modelo sino el solver (§7.1: SA logra
  10/10 en hard con el mismo 3B).

**Respuesta a Q2**: para este problema, **un modelo pequeño (3B) con un buen
solver es el punto dulce calidad/coste**. El 8B mejora marginalmente la validez
(+3.3 pts de HCR) y la utilidad (+0.11) a cambio de ~2.3× más latencia por
instancia y ~2.2× más RAM. El presupuesto se invierte mejor en más búsqueda
(más iteraciones, repair, SA) que en más parámetros.

Nota: el 3B compensa con más iteraciones de búsqueda (1.83 vs 1.33): el solver
"trabaja más" cuando el generador es más débil — exactamente el comportamiento
para el que fue diseñado.

Gráficos en `experiments/results/model_comparison/`: `fig_size_vs_utility.png`,
`fig_latency_vs_utility.png`, `fig_hcr_by_difficulty.png`.

### 7.3. Estudio Monte Carlo (Q3)

15 réplicas × 6 instancias estratificadas (2 easy, 2 medium, 2 hard, subset
`data/benchmark_mc.jsonl`), solver por defecto (Beam k=4, repair=2), generador
**sin caché** para que cada réplica sea una ejecución independiente real:

| Instancia | U media ± σ | HCR | Latencia media (s) |
|---|---|---|---|
| easy_01 | 0.930 ± 0.000 | 100 % | 2.1 |
| easy_05 | 0.897 ± 0.021 | 100 % | 2.2 |
| medium_01 | 0.912 ± 0.036 | 100 % | 3.3 |
| medium_05 | 0.908 ± 0.009 | 100 % | 3.2 |
| hard_01 | **0.109 ± 0.289** | **13.3 %** | 16.9 |
| hard_05 | 0.920 ± 0.036 | 100 % | 7.6 |

Distribuciones por instancia en `experiments/results/monte_carlo/fig_mc_boxplot.png`;
histograma global en `fig_mc_histogram.png`; datos crudos en `monte_carlo_raw.csv`.

**Interpretación:**

- **La hipótesis de varianza se confirma**: las instancias easy/medium son
  prácticamente deterministas (σ ≤ 0.036, HCR 100 % en las 15 réplicas), pese a
  usar temperatura de generación 0.9. La búsqueda con reparación "absorbe" la
  estocasticidad del LLM cuando el espacio factible es amplio.
- **hard_01 exhibe un régimen bimodal**: en la mayoría de réplicas el solver no
  encuentra ninguna solución factible (U = 0) y ocasionalmente sí la encuentra
  (13.3 % de las réplicas), de ahí la desviación enorme (σ = 0.289). Para este
  tipo de instancia, la estrategia práctica es *re-ejecutar varias veces y
  quedarse con la mejor solución* — exactamente lo que motiva el estudio Monte
  Carlo.
- **La dificultad no es homogénea dentro del nivel "hard"**: hard_05 se resuelve
  de forma estable (100 % HCR, σ = 0.036), aunque tarda ~3.5× más que una easy.
  Lo que hace inviable a hard_01 es la conjunción de restricciones duras casi
  contradictorias, no la dificultad "promedio" del nivel.
- La latencia crece con la dificultad (2.1 s → 16.9 s por instancia): más
  iteraciones de beam y más intentos de reparación antes de agotar el
  presupuesto.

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
6. ✅ **Comparación entre configuraciones**: 11 solvers (Q1) × 3 modelos (Q2),
   más un estudio de estabilidad Monte Carlo (Q3).
7. ✅ **Análisis del comportamiento**: Wilcoxon, segmentación por dificultad,
   frontera coste/utilidad.

**Respuestas a las preguntas de investigación:**

- **Q1 — ¿Qué solver produce mejores mensajes?** La búsqueda importa más que
  el modelo: del 3 % de HCR del zero-shot se pasa al 97 % con Tree of Thoughts
  y al 93 % con Simulated Annealing. En instancias hard, los métodos
  estocásticos (SA) son los únicos que alcanzan el 100 % de validez. Entre los
  mejores solvers las diferencias de utilidad no son estadísticamente
  significativas; la elección práctica es coste vs robustez en hard.
- **Q4 — ¿Aporta el repair?** Es el componente individual más valioso: pasar
  de 0 a 1 intento de reparación sube la HCR del 17 % al 70 %; con 3 intentos
  llega al 87 %.
- **Q2 — ¿Modelo grande o pequeño?** Un modelo pequeño basta: el 3B resuelve
  el 100 % de las instancias easy/medium y el 90 % global; pasar al 8B solo
  añade +3.3 pts de HCR a cambio de ~2.3× más latencia y ~2.2× más RAM. El
  presupuesto rinde más invertido en búsqueda que en parámetros.
- **Q3 — ¿Es estable el sistema?** Sí en easy/medium (σ ≤ 0.04, HCR 100 % en
  15 réplicas); en instancias hard extremas el resultado es bimodal
  (hard_01: HCR 13 %), lo que justifica re-ejecutar y quedarse con la mejor
  solución.

La conclusión general: **un LLM pequeño y local, envuelto en búsqueda
heurística con reparación dirigida y validación determinista, resuelve un CSP
textual que el mismo LLM es incapaz de resolver en zero-shot.** El valor no
está en el tamaño del modelo sino en la arquitectura de búsqueda que lo rodea.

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

```bash
# 1) Activar entorno (macOS/Linux)
cd proyecto-final-ia
source .venv/bin/activate

# 2) Tests unitarios (sin LLM)
pytest tests/ -v                                    # 38 tests

# 3) Arrancar el servidor de LM Studio (los modelos se cargan JIT)
lms server start --port 1234

# 4) Probar una instancia
python -m src.main --instance data/example.json

# 5) Benchmark completo de solvers (Q1)
python -m experiments.run_benchmark
python -m experiments.analyze

# 6) Monte Carlo — variabilidad (Q3)
python -m experiments.monte_carlo --instances data/benchmark_mc.jsonl \
    --n-trials 15 --limit 6

# 7) Comparativa de modelos (Q2) — LM Studio recarga el modelo entre runs
python -m experiments.model_comparison --model small_3b
python -m experiments.model_comparison --model large_8b
python -m experiments.model_comparison --analyze
```
