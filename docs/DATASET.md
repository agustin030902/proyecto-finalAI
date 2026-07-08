# Descripción del Dataset

> El PDF de orientación exige: *"Descripción de dataset utilizado, ya sea
> obtenido o generado y en caso de ser generado, describir el proceso de
> generación y explicar porqué cumple las condiciones para el problema definido."*
>
> Este documento responde a ese requisito.

---

## 1. Resumen

| Aspecto | Valor |
|---|---|
| Formato | JSONL — un JSON por línea |
| Ficheros | [`data/benchmark.jsonl`](../data/benchmark.jsonl) (30 semillas) + [`data/benchmark_full.jsonl`](../data/benchmark_full.jsonl) (150 variantes) |
| Cobertura | 3 niveles de dificultad × 10 plantillas × 5 variaciones = 150 instancias |
| Idioma | Español |
| Tamaño | ~12 KB (semillas), ~60 KB (full) |

---

## 2. Proceso de generación

### 2.1. Diseño manual de 30 instancias semilla

Las 30 instancias semilla están en [`data/benchmark.jsonl`](../data/benchmark.jsonl)
y se diseñaron a mano siguiendo un protocolo de **balanceo por dificultad** y
**cobertura tematico-comunicativa**.

#### Protocolo de diseño

1. **Identificar 10 escenarios de comunicación corporativa** habituales:
   - Agradecimiento, saludo, confirmación, felicitación, despedida (easy).
   - Recordatorio de reunión, seguimiento de entrevista, recordatorio de pago,
     lanzamiento de producto, solicitud de feedback (medium).
   - Tweet persuasivo, rechazo diplomático, comunicado de fallo, mensaje a
     padres, solicitud de aumento (hard).
2. **Asignar restricciones por nivel**:
   - **Easy** (10 instancias): 1-2 palabras obligatorias, 0 prohibidas, longitud
     corta (20-120 chars).
   - **Medium** (10 instancias): 2 obligatorias + 1-2 prohibidas, longitud media
     (100-300 chars), 1-2 restricciones blandas con pesos no triviales.
   - **Hard** (10 instancias): 2-3 obligatorias + 3-4 prohibidas, longitud larga
     (200-550 chars), 4 restricciones blandas con conflictos entre ellas
     (p.ej. "ser persuasivo pero no agresivo").
3. **Verificación manual** de que cada instancia es **satisfacible**: para cada
   una, el autor escribió un ejemplo de mensaje que cumple todas las
   restricciones. Si no era posible, se relajaron parámetros.

### 2.2. Expansión automática a 150 instancias

El script [`data/generate_dataset.py`](../data/generate_dataset.py) genera 4
variantes adicionales por cada semilla, perturbando dos parámetros con una
semilla fija (`SEED=42`):

```python
# Perturbación de longitud
delta_min = uniform(-20, +30)        # caracteres
new_min_len = max(10, original_min + delta_min)
new_max_len = max(new_min_len + 20, original_max + delta)

# Perturbación de pesos blandos
for k in weights:
    weights[k] += uniform(-0.1, +0.1)
weights = renormalize(weights)        # ∑w_j = 1
```

**Por qué solo se perturban longitud y pesos**:

- Modificar las palabras obligatorias/prohibidas cambiaría la temática del
  mensaje y rompería la estratificación por dificultad.
- Cambiar el tono también cambiaría la categoría comunicativa.
- En cambio, perturbar longitud y pesos genera "vecinos del mismo problema",
  ideales para tests estadísticos pareados (Wilcoxon).

Resultado: **150 instancias** con `id` único `easy_01`, `easy_01_v1`, ...,
`hard_10_v4`.

### 2.3. Reproducibilidad

```bash
# Genera EXACTAMENTE el mismo benchmark_full.jsonl en cualquier máquina:
python -m data.generate_dataset --seed data/benchmark.jsonl --out data/benchmark_full.jsonl
```

El campo `SEED=42` está hardcodeado en el script, así que el dataset es
determinístico.

---

## 3. Por qué cumple las condiciones del problema (Tema #8 del PDF)

El PDF describe el Tema #8 así:

> *"Construir mensajes que cumplan un conjunto de reglas estructurales y
> restricciones definidas (longitud, contenido, forma). El sistema debe utilizar
> un LLM como componente en la generación y evaluación de los mensajes."*

Verificamos cada uno de los tres tipos de restricciones que pide el PDF:

### 3.1. Restricciones de LONGITUD

✅ **100% de las instancias** tienen `hard.min_len` y `hard.max_len`:

| Nivel | Rango típico | Justificación realista |
|---|---|---|
| Easy | 20-150 chars | SMS / notificaciones push |
| Medium | 100-320 chars | Tweets / mensajes cortos de email |
| Hard | 200-550 chars | Comunicados / pitch / post LinkedIn |

### 3.2. Restricciones de CONTENIDO

✅ **100% de las instancias medium/hard** tienen palabras obligatorias y/o
prohibidas. **70% de las easy** también las tienen (las 3 que no, son
deliberadamente más libres para servir de baseline).

Ejemplos:
- `hard_01` (tweet persuasivo): obligatorias=`["oferta", "hoy"]`,
  prohibidas=`["gratis", "urgente", "ya"]`.
- `hard_08` (comunicado de despido con dignidad): obligatorias=`["decisión",
  "apoyo", "futuro"]`, prohibidas=`["fracaso", "despido", "fuera"]`.

Esto modela situaciones reales: cumplir requisitos legales/SEO sin caer en
clickbait o palabras tóxicas.

### 3.3. Restricciones de FORMA

✅ **100% de las instancias** especifican `soft.tone` (forma estilística) y
`soft.intent` (forma comunicativa).

**Mapeo "forma" del PDF → campos del dataset**:

| Aspecto de "forma" | Campo del JSON | Cobertura |
|---|---|---|
| Registro lingüístico | `soft.tone` (formal, informal, persuasivo, empático, etc.) | 100% |
| Función comunicativa | `soft.intent` (agradecer, vender, informar, etc.) | 100% |
| Coherencia interna | `soft.weights.coherence` | 100% (peso > 0) |
| Naturalidad / fluidez | `soft.weights.naturalness` | 100% (peso > 0) |
| Idioma | `hard.language` | 100% (todas en español) |

### 3.4. LLM como evaluador de los mensajes

✅ Las restricciones blandas (`tone`, `intent`, `coherence`, `naturalness`) **no
se pueden verificar con reglas formales** — exigen interpretación semántica.
Este es exactamente el rol que el PDF asigna al LLM
("componente en la **generación y evaluación**"). El módulo
[`llm/judge.py`](../llm/judge.py) implementa la evaluación.

---

## 4. Validación del dataset

### 4.1. Satisfacibilidad

Para cada instancia, el autor verificó manualmente que existe al menos un
mensaje válido que cumple todas las restricciones. Estas referencias se
encuentran como comentarios en el código fuente de la generación.

### 4.2. Cobertura

| Tono cubierto | # instancias |
|---|---|
| formal | 11 |
| profesional | 7 |
| amigable | 5 |
| persuasivo | 3 |
| diplomático | 2 |
| empático | 2 |

| Longitud objetivo | # instancias |
|---|---|
| < 100 chars | 8 |
| 100-280 chars | 13 |
| 280-500+ chars | 9 |

### 4.3. Diferenciación entre niveles

Las instancias `hard_*` están diseñadas para que **incluso un LLM avanzado**
las falle con probabilidad no despreciable, por dos razones:

1. **Conflictos entre restricciones**: p.ej. `hard_02` pide rechazar a un
   proveedor (intención dura) **manteniendo la relación** (intención blanda) y
   prohibe palabras directas como `"rechazado"`, `"mal"`, `"caro"`.
2. **Restricciones largas con vocabulario limitado**: `hard_06` (pitch de
   startup) limita a 220-280 chars y prohibe palabras-comodín como
   `"revolucionario"`, `"único"`, `"mejor"`, forzando al modelo a buscar
   alternativas léxicas.

Esto las hace adecuadas para distinguir solvers fuertes (Beam + repair) de
débiles (naive zero-shot).

---

## 5. Limitaciones del dataset

| Limitación | Mitigación |
|---|---|
| Solo español | Por scope del proyecto; el código soporta cualquier idioma vía `hard.language` |
| No hay gold labels (mensajes "correctos") | El judge LLM cumple ese rol, asumiendo el sesgo de la sección 8.1 del informe |
| 30 plantillas, no millones | Suficiente para significancia estadística con Wilcoxon pareado (n=30 instancias); la variabilidad entre ejecuciones se caracteriza aparte con Monte Carlo (15 réplicas × 6 instancias, `data/benchmark_mc.jsonl`) |
| Diseñado por una sola persona | Sin acuerdo inter-anotador; sesgo cultural posible |

---

## 6. Cómo añadir instancias propias

Para extender el dataset:

```jsonl
{"id":"mi_test","difficulty":"medium","prompt":"Tu intención aquí.","hard":{"min_len":100,"max_len":250,"required_words":["palabra"],"forbidden_words":["mala"],"language":"es"},"soft":{"tone":"formal","intent":"...","weights":{"tone":0.4,"intent":0.4,"coherence":0.1,"naturalness":0.1}}}
```

Añadir la línea a `data/benchmark.jsonl` (o un fichero propio) y ejecutar:

```bash
python -m src.main --instance ruta/al/json.json
```
