# Destilación de conocimiento vs. pérdida por cuantización en YOLO (detección de daños viales)

Código y resultados del paper (IEEE, en preparación) que estudia si la **destilación de conocimiento (KD)** hace que
un detector YOLO ligero (YOLO11n) **pierda menos precisión y calibración al cuantizarse a INT8**, con cuantización
post-entrenamiento (PTQ) y con entrenamiento consciente de la cuantización (QAT). El estudio se hace en dos
subconjuntos de RDD2022: **India** y **Japón** (réplica).

**Estado (2026-11-26):** pipeline completo en los dos datasets (India: Fases 0–9; Japón: J1–J9). 114.5 h de GPU.

| Documento | Contenido |
|---|---|
| [CLAUDE.md](CLAUDE.md) | Diseño experimental completo (D1–D9) y reglas del proyecto; lo que no se cambia sin justificarlo |
| [results/LOG.md](results/LOG.md) | Bitácora con fecha, comando y resultado de cada fase |
| [analisis_extendido.md](analisis_extendido.md) · [analisis_breve.md](analisis_breve.md) | Discusión de los hallazgos (India) |
| [presentacion.md](presentacion.md) · [presentacion_desarrollo.md](presentacion_desarrollo.md) | Guion del primer avance (2026-10-31) |
| `results/tables/protocol_deviations.csv` | Desviaciones del protocolo, con motivo y si fueron antes o después de ver test |

## Contenido

1. [Resultados](#1-resultados)
2. [Diseño del estudio](#2-diseño-del-estudio)
3. [Entorno e instalación](#3-entorno-e-instalación)
4. [Estructura del repositorio](#4-estructura-del-repositorio)
5. [Cómo reproducir: pipeline](#5-cómo-reproducir-pipeline)
6. [Detalle por fase](#6-detalle-por-fase)
7. [Exploraciones y análisis de sensibilidad](#7-exploraciones-y-análisis-de-sensibilidad)
8. [Reproducibilidad, desviaciones y cómputo](#8-reproducibilidad-desviaciones-y-cómputo)
9. [Licencia](#9-licencia)
10. [Créditos y referencias](#10-créditos-y-referencias)

---

## 1. Resultados

Todo en el split **test**, con letterbox cuadrado 640×640 y batch 1; media ± d.e. de 3 semillas de entrenamiento
(el maestro tiene una corrida). IN = India, JP = Japón. Las tablas salen de `python -m src.report.paper_tables`
(`results/tables/paper/`, en CSV, Markdown y LaTeX) y llevan la numeración del paper.

### 1.1 Hallazgos principales

- **La KD no mejora al alumno en FP32:** +0.006 de mAP@0.5 en India y −0.004 en Japón, ninguno concluyente.
- **La KD no reduce la pérdida por cuantización:** con PTQ INT8, el alumno KD pierde 0.004 menos en los dos datasets,
  sin significancia tras Holm. Con QAT, el signo cambia entre datasets.
- **La KD no mejora la calibración tras cuantizar.** El único contraste significativo del estudio (H4a, Japón) va
  **en contra** de la KD, lo apoyan 2 de 3 semillas (la tercera va en sentido contrario) y no se repite en India.
- **KD + PTQ no alcanza a base + QAT** (−0.019 en India, −0.005 en Japón; no inferioridad no demostrada).
- **Ningún contraste se replica entre los dos datasets.**
- **Hallazgos robustos en ambos datasets, independientes de la KD:**
  - la PTQ implícita de TensorRT pierde 1.8–3.5 puntos de mAP@0.5; la PTQ con ModelOpt (Q/DQ explícito), 0.6–1.3;
  - FP16 no pierde nada, y OpenVINO INT8 (CPU) casi nada;
  - la QAT baja el ECE de los alumnos (~0.08–0.09) en los dos datasets;
  - el maestro YOLO11m colapsa con la PTQ de TensorRT (pierde 0.18–0.24) por valores extremos en las activaciones
    de su cabeza.
- **Eficiencia:** INT8 es 2.4× más rápido que FP32 en GPU y 1.7× en CPU, con un tercio del tamaño. La KD no cambia
  la eficiencia (misma arquitectura).

### 1.2 Contrastes de hipótesis (Tabla VII)

D > 0 favorece al alumno destilado. C: confirmatoria (p ajustado con Holm dentro de cada dataset); E: exploratoria
(solo IC). IC 95 %, salvo H5 (IC 90 %, no inferioridad con δ = 0.010). Rep.: C significativa, o E con IC sin el 0, y
del mismo signo en ambos datasets.

| P | Hip. | Tipo | Estadístico D | D [IC] IN | p IN | D [IC] JP | p JP | Rep. |
|---|---|---|---|---|---|---|---|---|
| P1 | H1 | E | mAP KD − base, FP32 | +0.006 [−0.014, +0.016] | — | −0.004 [−0.013, +0.007] | — | no |
| P2 | H2a | E | mAP KD − base, PTQ INT8 | +0.010 [−0.007, +0.019] | — | +0.001 [−0.009, +0.011] | — | no |
| P2 | H2b | E | mAP KD − base, QAT INT8 | +0.001 [−0.015, +0.013] | — | +0.002 [−0.007, +0.013] | — | no |
| P3 | H3a | C | pérdida base − KD, PTQ INT8 | +0.004 [−0.007, +0.015] | 1.000 | +0.004 [−0.003, +0.010] | 0.566 | no |
| P3 | H3b | C | pérdida base − KD, QAT INT8 | −0.005 [−0.020, +0.015] | 1.000 | +0.006 [−0.001, +0.013] | 0.388 | no |
| P4 | H4a | C | ECE base − KD, PTQ INT8 | −0.016 [−0.031, +0.013] | 1.000 | **−0.025 [−0.035, −0.014]** | **0.005** | no |
| P4 | H4b | C | ECE base − KD, QAT INT8 | −0.008 [−0.027, +0.014] | 1.000 | +0.003 [−0.006, +0.015] | 0.655 | no |
| P4 | H4c | E | ΔECE base − KD, PTQ INT8 | −0.007 [−0.031, +0.021] | — | −0.025 [−0.034, −0.015] | — | no |
| P4 | H4d | E | ΔECE base − KD, QAT INT8 | +0.001 [−0.027, +0.018] | — | +0.003 [−0.006, +0.014] | — | no |
| P5 | H5 | C | mAP (KD + PTQ) − (base + QAT) | −0.019 [−0.033, −0.009] | 1.000 | −0.005 [−0.014, +0.004] | 0.566 | no |

Signos por semilla, valores p crudos y D por semilla: `results/tables/hypothesis_tests.csv` (India) y
`results/japan/tables/hypothesis_tests.csv` (Japón). Exploratorios E01–E18: `exploratory.csv` de cada dataset.

**Sobre H4a en Japón:** el alumno KD queda peor calibrado que el base tras la PTQ porque el ECE de los alumnos base
s1 y s2 **mejora** al cuantizar (0.143 → 0.079 y 0.153 → 0.091), mientras el de los KD casi no cambia. El bootstrap
solo remuestrea imágenes de test: no captura la variación entre semillas ni la del conjunto de calibración, y en
India el ECE de TensorRT INT8 varió de 0.058 a 0.115 según ese conjunto (sección 7.1).

### 1.3 Desempeño en FP32 (Tabla V)

TensorRT FP32, batch 1.

| Modelo | mAP@0.5 | mAP@0.5:0.95 | AP D40 | Prec. | ECE |
|---|---|---|---|---|---|
| Maestro (IN) | 0.329 | 0.141 | 0.413 | 0.382 | 0.097 |
| Base (IN) | 0.310 ± 0.020 | 0.129 ± 0.007 | 0.378 ± 0.020 | 0.375 ± 0.046 | 0.088 ± 0.043 |
| Destilado (IN) | 0.316 ± 0.005 | 0.129 ± 0.002 | 0.401 ± 0.012 | 0.373 ± 0.022 | 0.098 ± 0.044 |
| Maestro (JP) | 0.553 | 0.249 | 0.622 | 0.580 | 0.166 |
| Base (JP) | 0.517 ± 0.002 | 0.231 ± 0.002 | 0.581 ± 0.005 | 0.556 ± 0.015 | 0.139 ± 0.016 |
| Destilado (JP) | 0.513 ± 0.010 | 0.229 ± 0.004 | 0.546 ± 0.030 | 0.562 ± 0.016 | 0.139 ± 0.018 |

### 1.4 Pérdida por cuantización y calibración en GPU (Tabla VI)

ΔmAP@0.5 = mAP del TensorRT FP32 del mismo modelo − mAP cuantizado; ECE del modelo cuantizado. PTQ-MO: PTQ con
ModelOpt (Q/DQ explícito), el control sin ajuste fino de la QAT.

| Modelo | Método | ΔmAP@0.5 (IN) | ECE (IN) | ΔmAP@0.5 (JP) | ECE (JP) |
|---|---|---|---|---|---|
| Maestro | PTQ FP16 | 0.001 | 0.097 | 0.001 | 0.167 |
| Maestro | PTQ INT8 | 0.178 | — ¹ | 0.237 | 0.259 |
| Base | PTQ FP16 | 0.003 ± 0.003 | 0.086 ± 0.042 | 0.000 ± 0.001 | 0.140 ± 0.016 |
| Base | PTQ INT8 | 0.035 ± 0.009 | 0.096 ± 0.056 | 0.022 ± 0.010 | 0.109 ± 0.042 |
| Base | PTQ-MO INT8 | 0.006 ± 0.009 | 0.110 ± 0.047 | 0.006 ± 0.008 | 0.158 ± 0.027 |
| Base | QAT INT8 | 0.006 ± 0.003 | 0.077 ± 0.020 | 0.016 ± 0.005 | 0.088 ± 0.026 |
| Destilado | PTQ FP16 | 0.000 ± 0.001 | 0.098 ± 0.042 | 0.001 ± 0.001 | 0.138 ± 0.017 |
| Destilado | PTQ INT8 | 0.031 ± 0.007 | 0.113 ± 0.065 | 0.018 ± 0.019 | 0.134 ± 0.008 |
| Destilado | PTQ-MO INT8 | 0.013 ± 0.003 | 0.112 ± 0.062 | 0.009 ± 0.006 | 0.148 ± 0.020 |
| Destilado | QAT INT8 | 0.011 ± 0.009 | 0.085 ± 0.032 | 0.010 ± 0.003 | 0.086 ± 0.011 |

¹ Ninguna detección con confianza ≥ 0.25: el ECE no está definido.

- **La ganancia de la QAT viene del esquema de ModelOpt, no del ajuste fino:** el control PTQ-MO ya pierde casi lo
  mismo que la QAT (India) o menos (Japón, donde el ajuste fino baja la mAP 0.010 en los alumnos base). El ajuste
  fino sí mejora el ECE en los dos datasets.
- **Por qué PTQ-MO pierde menos que la PTQ implícita:** cuantiza casi las mismas convoluciones (81 frente a 79 de
  88 con pesos INT8), pero deja más cómputo en FP16: ~41 % de las capas de cómputo en INT8, frente a ~65 % con la
  PTQ implícita. Eso también explica su ~15 % más de latencia. Es descriptivo: el mecanismo no se aisló.
- **OpenVINO INT8 (CPU)** casi no pierde: ΔmAP@0.5 de −0.004 a +0.012 en India y de −0.017 a +0.003 en Japón. En
  Japón, los alumnos KD s1 y s2 **ganan** 0.017 y 0.008 en INT8, casi todo en D40 (reordenamiento de confianzas, no
  más detecciones; ver LOG del 2026-11-25). OpenVINO no entra en la familia confirmatoria.

![mAP vs. método de cuantización, India](results/figures/map_vs_cuantizacion.png)
![mAP vs. método de cuantización, Japón](results/japan/figures/map_vs_cuantizacion.png)

*mAP@0.5 y mAP@0.5:0.95 de ambos alumnos por método de cuantización (media ± d.e. y cada semilla). Arriba India,
abajo Japón.*

### 1.5 Eficiencia (Tabla VIII)

Solo India (D9): la latencia depende de la arquitectura, no de los datos. Batch 1, 640 × 640; latencia media de
inferencia ± d.e. entre los 6 alumnos (3 repeticiones de 500 medidas cada uno); FPS = 1000 / latencia media; reloj SM
de la GPU fijado en 2505 MHz.

| Plataforma | Precisión | Tamaño (MB) | Latencia (ms) | FPS |
|---|---|---|---|---|
| RTX 4060 | FP32 | 12.9 | 1.70 ± 0.01 | 589 |
| RTX 4060 | FP16 | 7.5 | 0.87 ± 0.01 | 1146 |
| RTX 4060 | PTQ INT8 | 4.5 | 0.71 ± 0.01 | 1408 |
| RTX 4060 | PTQ-MO INT8 | 4.5 | 0.83 ± 0.02 | 1202 |
| RTX 4060 | QAT INT8 | 4.5 | 0.82 ± 0.01 | 1214 |
| i7-12700KF | FP32 | 10.2 | 15.55 ± 0.15 | 64 |
| i7-12700KF | PTQ INT8 | 3.2 | 8.98 ± 0.15 | 111 |

**Verificación en Japón (J8):** la latencia media por motor y precisión difirió de la de India menos de 6 %
(TensorRT ≤ 2 %; OpenVINO +2.9 % en FP32 y +5.6 % en INT8).

---

## 2. Diseño del estudio

El diseño completo, con todas sus reglas, está en [CLAUDE.md](CLAUDE.md) (D1–D9). Aquí va lo necesario para
entender los resultados.

### 2.1 Idea del experimento

```
                    ┌──────────────── maestro YOLO11m (congelado) ───────────────┐
                    │                                                             ▼
RDD2022 India/Japón ──► alumno YOLO11n BASE (solo L_det)          alumno YOLO11n KD (L_det + λ·L_CWD)
                               │                                                 │
                               ▼                                                 ▼
              GPU: FP32 · FP16 · INT8 PTQ · INT8 PTQ-MO · INT8 QAT     (lo mismo para el alumno KD)
              CPU: FP32 · INT8 (OpenVINO)
                               │                                                 │
                               └─────► evaluación en test, ECE, bootstrap ◄──────┘
```

Los dos alumnos usan exactamente los mismos hiperparámetros: **la única diferencia es la pérdida de destilación
CWD**. Cada alumno se entrena con 3 semillas (0, 1, 2). En total, por dataset: 7 modelos FP32 (maestro + 6
alumnos), 45 exportaciones y 52 evaluaciones en test.

### 2.2 Objetivos, preguntas e hipótesis

**Objetivo general:** evaluar si la KD mejora el desempeño y la calibración de un YOLO11n cuantizado a INT8 con PTQ y
QAT, y si reduce su pérdida respecto de la versión FP32, en la detección de daños viales.

| OE | Objetivo específico | P | Pregunta | H | Estadístico D | Contraste | Tipo |
|---|---|---|---|---|---|---|---|
| OE1 | Entrenar YOLO11n con y sin KD (maestro YOLO11m) y comparar en FP32 | **P1** | ¿La KD mejora al alumno en FP32? | H1 | mAP50 KD − mAP50 base, FP32 | bilateral | exploratoria |
| OE2 | Cuantizar ambos alumnos a INT8 (PTQ y QAT) y comparar su mAP cuantizada y su pérdida | **P2** | ¿El alumno KD cuantizado supera al base cuantizado con el mismo método? | H2a | mAP50 KD − mAP50 base, PTQ INT8 | bilateral | exploratoria |
| | | | | H2b | mAP50 KD − mAP50 base, QAT INT8 | bilateral | exploratoria |
| OE2 | (mismo) | **P3** | ¿La KD reduce la pérdida de mAP por cuantización? | H3a | dmAP50 base − dmAP50 KD, PTQ INT8 | bilateral | **confirmatoria** |
| | | | | H3b | dmAP50 base − dmAP50 KD, QAT INT8 | bilateral | **confirmatoria** |
| OE3 | Evaluar si el alumno KD tiene mejor ECE tras cuantizar y si se deteriora menos | **P4** | ¿El alumno KD cuantizado está mejor calibrado y su calibración se deteriora menos? | H4a | ECE base − ECE KD, PTQ INT8 | bilateral | **confirmatoria** |
| | | | | H4b | ECE base − ECE KD, QAT INT8 | bilateral | **confirmatoria** |
| | | | | H4c | ΔECE base − ΔECE KD, PTQ INT8 | bilateral | exploratoria |
| | | | | H4d | ΔECE base − ΔECE KD, QAT INT8 | bilateral | exploratoria |
| OE4 | Determinar si el alumno KD con PTQ no es inferior al base con QAT | **P5** | ¿KD + PTQ alcanza a base + QAT? | H5 | mAP50 (KD + PTQ INT8) − mAP50 (base + QAT INT8) | no inferioridad, δ = 0.010 | **confirmatoria** |
| OE5 | Medir la eficiencia en GPU y CPU | — | Descriptivo | — | latencia, FPS, MB | — | — |

Relación entre P1, P2 y P3: **H2 = H1 + H3** (la ventaja del alumno KD cuantizado es su ventaja en FP32 más su menor
pérdida). Las preguntas se replantearon el 2026-11-02 (antes eran P1 = pérdida, P2 = calibración, P3 = KD + PTQ
frente a base + QAT); los 5 contrastes confirmatorios no cambiaron, solo su nombre.

### 2.3 Definiciones y análisis estadístico (D6–D7)

- **dmAP50** = mAP@0.5(FP32) − mAP@0.5(cuantizado), 4 clases, **dentro del mismo motor** (GPU: TensorRT FP32 −
  TensorRT cuantizado; CPU: OpenVINO FP32 − OpenVINO INT8).
- **ECE:** detecciones con confianza ≥ 0.25, emparejadas de mayor a menor confianza con la caja real libre de mayor
  IoU (≥ 0.5); correcta si coincide la clase; 15 intervalos de igual ancho. **ΔECE** = ECE(INT8) − ECE(FP32).
- **Convención de signo:** D > 0 favorece SIEMPRE al alumno KD.
- **Bootstrap pareado:** B = 1 000 remuestreos con reemplazo de las imágenes de test (semilla 42), con los mismos
  índices para todos los modelos. Cada diferencia se calcula por semilla (base_s frente a KD_s) y se promedia sobre
  las 3 semillas. La mAP de cada réplica usa los aciertos exactos de Ultralytics por imagen y su misma
  `ap_per_class`.
- **Valor p (bootstrap centrado, Efron y Tibshirani, 1993), solo en las confirmatorias:**
  - bilateral: p = (1 + #{ |D\*_b − D_obs| ≥ |D_obs| }) / (B + 1)
  - H5 (unilateral): p = (1 + #{ D\*_b − D_obs ≥ D_obs + δ }) / (B + 1)
- **Familia confirmatoria:** H3a, H3b, H4a, H4b y H5, α global = 0.05, corrección de Holm; se reportan p crudo y
  ajustado. H5 concluye no inferioridad si el límite inferior del IC 90 % supera −δ.
- **Exploratorias** (H1, H2a, H2b, H4c, H4d y E01–E18): IC 95 % por percentiles, sin valor p. Las H exploratorias
  se agregaron el 2026-11-02, después de ver test en India y antes en Japón.
- **Consistencia entre semillas:** signo de D en cada semilla (p. ej., "2/3 semillas positivas"), descriptivo.
- **Dos datasets:** análisis completo por separado (cada uno con su familia y su Holm); la coincidencia entre
  datasets se reporta de forma descriptiva (columna "Rep." de la Tabla VII).

### 2.4 Datos (D1, D9)

Fuente: el `train` oficial de RDD2022 (su test no tiene etiquetas), de donde salen train, validación y test. Clases:
**D00** (grieta longitudinal), **D10** (grieta transversal), **D20** (piel de cocodrilo) y **D40** (bache).

**Tabla III. Partición** (columnas de clase: instancias; Fondo: imágenes sin daños)

| Partición | Imágenes | D00 | D10 | D20 | D40 | Fondo |
|---|---|---|---|---|---|---|
| IN: entren. | 5 396 | 1 097 | 50 | 1 417 | 2 241 | 3 138 |
| IN: valid. | 1 144 | 231 | 9 | 304 | 482 | 673 |
| IN: prueba | 1 166 | 227 | 9 | 300 | 464 | 672 |
| IN: total | 7 706 | 1 555 | 68 | 2 021 | 3 187 | 4 483 |
| JP: entren. | 7 346 | 2 833 | 2 794 | 4 354 | 1 560 | 1 824 |
| JP: valid. | 1 595 | 611 | 594 | 919 | 322 | 391 |
| JP: prueba | 1 565 | 605 | 591 | 925 | 361 | 391 |
| JP: total | 10 506 | 4 049 | 3 979 | 6 198 | 2 243 | 2 606 |

| | India | Japón |
|---|---|---|
| Imágenes de fondo | 58.2 % | 24.8 % |
| Tamaño de imagen | 720×720 | 600×600, 540×540 y 1024×1024 |
| Cajas eliminadas (otras clases) | D01, D11, D43, D44, D50 y una caja "D0w0" | 8 284 de D43, D44 y D50; 1 de D20 < 1 px |

- **Limpieza:** se eliminan solo las cajas de otras etiquetas; ninguna imagen se elimina. Las imágenes sin cajas se
  conservan como fondo. Auditoría en `results/tables/data_audit.csv` y `results/japan/tables/data_audit.csv`.
- **Partición:** 70/15/15 con estratificación iterativa multietiqueta (Sechidis et al., 2011) sobre la presencia
  por imagen de las 4 clases + fondo; semilla 42.
- **Calibración INT8:** 500 imágenes de train, estratificadas; nunca se calibra con validación ni test.
- **Limitación conocida (India):** D10 tiene solo 68 instancias (9 en test). La mAP de 4 clases es la métrica
  principal y la mAP sin D10 se reporta como sensibilidad. En Japón D10 es abundante.

### 2.5 Modelos y cuantización (D2–D5)

| Elemento | Configuración |
|---|---|
| Maestro | YOLO11m (pesos COCO), 300 épocas, paciencia 50, semilla 0 |
| Alumnos | YOLO11n (pesos COCO), 300 épocas sin parada temprana, semillas 0, 1 y 2; se usa best.pt por validación |
| Entrenamiento común | imgsz 640, batch 8, SGD (lr0 0.01, lrf 0.01, momentum 0.937), aumentación por defecto de Ultralytics, AMP, `deterministic=True`, caché en disco |
| Destilación | CWD (Shu et al., 2021) sobre las 3 entradas de la cabeza (P3, P4, P5); τ = 1; λ = 1.0 por piloto en cada dataset |
| PTQ GPU | Exportador de Ultralytics 8.4.164 + TensorRT 10.16: FP32, FP16 e INT8 implícito (calibración MinMax) |
| PTQ CPU | OpenVINO 2026.4: FP32 e INT8 con NNCF |
| PTQ-MO y QAT | NVIDIA ModelOpt, Q/DQ explícito INT8 (pesos por canal, activaciones por tensor, calibrador "max") → ONNX → TensorRT; QAT con 30 épocas de ajuste fino (lr0 0.001, sin warmup ni mosaico, solo L_det) |

---

## 3. Entorno e instalación

| Elemento | Valor |
|---|---|
| GPU / CPU / RAM | NVIDIA RTX 4060 8 GB · Intel i7-12700KF · 32 GB (24 GB asignados a WSL) |
| Sistema | WSL2 (Ubuntu 26.04) sobre Windows 11 |
| Python | 3.13, en el venv `~/.venvs/yolokd` (disco de Linux) |
| Librerías clave | PyTorch 2.14 (CUDA 13.0), ultralytics **8.4.164**, TensorRT **10.16**, OpenVINO 2026.4, NNCF 3.4, ModelOpt |
| Driver NVIDIA | 621.24 (CUDA 13.5) |

Dos versiones están fijadas a propósito:

- **TensorRT 10, no 11.** La rama 10 conserva la cuantización INT8 implícita con calibrador; la 11 obliga a
  cuantización explícita Q/DQ. TensorRT 10 no tiene versión para Python 3.14, por eso se usa 3.13.
- **ultralytics 8.4.164.** El calibrador INT8 depende de la versión del exportador de Ultralytics.

### Instalación (una sola vez, en WSL)

```bash
cd "/mnt/d/1-Personal/5-Studies/MaestriaIA/S2/Vision de computadora/proyecto_yolo/Codigo"
bash scripts/setup_wsl.sh            # instala uv, crea el venv con Python 3.13 e instala requirements.txt
source ~/.venvs/yolokd/bin/activate
python scripts/check_env.py          # verifica CUDA, TensorRT, OpenVINO y ultralytics → results/env_check.json
```

- `requirements.txt`: dependencias directas con versión fija. `requirements.lock.txt`: entorno completo congelado.
- El código vive en `D:` (en WSL, `/mnt/d/...`), pero el venv y las imágenes convertidas viven en el disco de Linux
  (`~/.venvs/yolokd`, `~/datasets/rdd2022_india_yolo` y `~/datasets/rdd2022_japan_yolo`), porque leer miles de
  archivos desde `/mnt/d` es lento. Los scripts calculan las rutas a partir de su propia ubicación.

### Corridas largas

Se lanzan dentro de `tmux` para que sigan si se cierra la terminal; conviene pausar las actualizaciones de Windows.

```bash
tmux new -s nombre          # abrir sesión
bash scripts/....sh         # lanzar
# Ctrl+B y luego D          → dejarlo corriendo
tmux attach -t nombre       # volver a verlo
```

---

## 4. Estructura del repositorio

```
Codigo/
├── CLAUDE.md, README.md          diseño experimental y esta guía
├── analisis_*.md, presentacion*.md   discusión de resultados y guion del primer avance
├── requirements.txt, requirements.lock.txt
├── configs/                      TODA la configuración (nada fijo dentro del código)
│   ├── data_prep.yaml            preparación de datos (clases, partición, calibración)
│   ├── data.yaml, calib.yaml     dataset y 500 imágenes de calibración (generados, no editar)
│   ├── train.yaml, kd.yaml       hiperparámetros de maestros y alumnos; CWD (maestro, τ, λ, piloto)
│   ├── quant.yaml, qat.yaml      PTQ (modelos y exportación) y QAT (configuración congelada)
│   ├── eval.yaml, stats.yaml     evaluación en test (D6) y estadística (D7)
│   ├── bench.yaml, report.yaml   eficiencia (D8) y tablas/figuras del paper
│   ├── timing.yaml, exploracion_ptq.yaml, sensibilidad_calib.yaml, calib_s43/s44.yaml   exploraciones
│   └── japan/                    los mismos archivos para Japón (solo cambian las rutas)
├── data/
│   ├── raw/                      RDD2022 original (no versionado)
│   └── splits/                   listas train/val/test/calib de India; japan/ para Japón (versionadas)
├── src/
│   ├── data/                     prepare_dataset (conversión, limpieza, partición, auditoría), dataset_stats
│   ├── train/                    train_teacher, train_student, cwd, check_kd, select_lambda, timing_test
│   ├── quant/                    export_all (PTQ), qat, engines_registry (SHA-256), engine_layers, sensibilidad_calib
│   ├── eval/                     evaluate (mAP, consistencia), ece, bootstrap (D7)
│   ├── bench/                    benchmark (D8)
│   ├── report/                   paper_tables, compute_budget y figuras
│   └── utils/                    configuración, selección de dataset, semillas y versiones
├── scripts/                      lanzadores .sh/.ps1, check_env.py y exploraciones
├── runs/                         corridas, pesos, exportaciones y evaluaciones (no versionado); japan/ para Japón
├── results/                      LOG.md, metrics.csv, tables/, figures/, bootstrap/; japan/ para Japón
└── paper/                        borrador del paper (no versionado)
```

- **Nombres de corridas:** `{rol}_{kd|base}_s{semilla}`, por ejemplo `student_kd_s1`. El maestro YOLO11m es
  `teacher_s0` y el YOLO11l, `teacher_l_s0`.
- **Exportaciones:** `runs/exports/{modelo}_{formato}_{precision}/` (India) y `runs/japan/exports/` (Japón).
- **Japón:** todos los scripts aceptan `--dataset japan` (por defecto `india`), que toma `configs/japan/` y escribe en
  `runs/japan/` y `results/japan/` con los mismos nombres de archivo que India.

---

## 5. Cómo reproducir: pipeline

En WSL, desde la raíz del proyecto y con el venv activado. Para Japón, agregar `--dataset japan` a cada comando
(Fase 1: `--config configs/japan/data_prep.yaml`; piloto de λ: `bash scripts/pilot_lambda.sh japan`).

| Fase | Qué hace | Comando (India) | GPU IN / JP |
|---|---|---|---|
| 0 | Entorno | `bash scripts/setup_wsl.sh` · `python scripts/check_env.py` | — |
| 1 | Datos, limpieza, partición, auditoría | `python -m src.data.prepare_dataset` · `python -m src.data.dataset_stats` | — |
| 1b | Pruebas de tiempo (AMP vs. FP32) | `bash scripts/fase1b_tiempos.sh` | 0.9 h / — |
| 2 | Maestro YOLO11m (2b: YOLO11l, solo India) | `bash scripts/train_teacher.sh` (`--rol maestro_l`) | 12.3 h / 5.6 h |
| 3 | Alumnos base, semillas 0–2 | `for s in 0 1 2; do bash scripts/train_student.sh --kd off --seed $s; done` | 8.2 h / 11.3 h |
| 4a | Prueba de humo y verificación de la KD | `bash scripts/train_student.sh --kd on --seed 0 --humo` + `python -m src.train.check_kd ...` | minutos |
| 4b | Piloto de λ y alumnos KD, semillas 0–2 | `bash scripts/pilot_lambda.sh` · `for s in 0 1 2; do bash scripts/train_student.sh --kd on --seed $s; done` | 22.0 h / 30.6 h |
| 5 | PTQ: TensorRT y OpenVINO (33 exportaciones) | `bash scripts/export_all.sh` | 1.4 h / 1.3 h |
| 5b | PTQ-MO y QAT con ModelOpt (12 exportaciones) | `bash scripts/qat.sh` | 7.1 h / 10.1 h |
| 6 | Evaluación en test (52 evaluaciones) | `bash scripts/evaluate.sh` | < 1 h |
| 7 | Estadística D7 (bootstrap, Holm) | `python -m src.eval.bootstrap` | CPU, ~50 min |
| 8 | Eficiencia (PowerShell como administrador) | `powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1` | ~20 min |
| 9 | Tablas y figuras del paper (ambos datasets) | `python -m src.report.paper_tables` | segundos |

- **Reanudables:** `export_all.sh`, `qat.sh`, `evaluate.sh` y `benchmark.ps1 --reanudar` continúan con lo que falte.
  Un alumno KD cortado se retoma con `--reanudar` (se anota en el LOG; no queda idéntico bit a bit).
- **Fase 7:** si las evaluaciones no guardaron los aciertos por imagen (`stats_por_imagen.npz`), antes ejecutar
  `python -m src.eval.evaluate --solo-stats`.
- **Presupuesto de cómputo:** `python -m src.report.compute_budget` → `results/tables/compute_budget.csv`.

| Fase (Japón) | Fecha | Resultado |
|---|---|---|
| J1 — Datos | 2026-10-18 | 10 506 imágenes, 24.8 % de fondo |
| J2 — Maestro YOLO11m | 2026-10-20 | best.pt época 81; val mAP@0.5 0.571 |
| J3 — Alumnos base | 2026-10-21 | val mAP@0.5 0.553 ± 0.001 |
| J4a / J4b — Humo KD y piloto de λ | 2026-10-31 | verificación OK; λ = 1.0 |
| J4c — Alumnos KD | 2026-11-25 | val mAP@0.5 0.551 ± 0.004 |
| J5 / J5b — PTQ, PTQ-MO y QAT | 2026-11-25 | 45 exportaciones, hashes OK |
| J6 — Evaluación en test | 2026-11-25 | consistencia OK |
| J7 — Estadística | 2026-11-26 | solo H4a rechaza H0 (en contra de la KD) |
| J8 — Eficiencia (verificación) | 2026-11-26 | < 6 % de diferencia con India |
| J9 — Tablas y figuras | 2026-11-26 | columnas JP en las tablas del paper |

---

## 6. Detalle por fase

### Fase 1b — Pruebas de tiempo

- Maestro YOLO11m: con AMP, 123 s por época y 4.2 GB; en FP32 satura los 8 GB y es unas 7 veces más lento.
- **Decisión:** AMP para todos los modelos. AMP no es cuantización: los pesos se guardan en FP32 y best.pt es el
  punto de partida de toda la cuantización. Detalle en `results/tables/timing.csv`.

### Fases 2 y 2b — Maestros (validación)

| Dataset | Maestro | best.pt (época) | val mAP@0.5 | val mAP@0.5:0.95 | AP D40 |
|---|---|---|---|---|---|
| India | **YOLO11m** | 148 | 0.345 | **0.147** | 0.437 |
| India | YOLO11l | 105 | 0.339 | 0.144 | 0.426 |
| Japón | YOLO11m | 81 | 0.571 | 0.277 | — |

En India se entrenó también un YOLO11l porque el 11m apenas superaba a los alumnos. La regla, fijada antes de ver su
resultado, era usarlo solo si superaba al 11m en al menos 0.010 de mAP@0.5:0.95 en validación. No lo hizo, así que
**el maestro es YOLO11m** en los dos datasets. Que un modelo un 26 % más grande no mejore indica que el techo lo pone
el conjunto de datos, no la capacidad.

### Fases 3 y 4b — Alumnos (validación)

best.pt revalidado con imgsz 640, batch 8, conf 0.001 e iou 0.7; media ± d.e. de 3 semillas.

| Dataset | Modelo | mAP@0.5 | mAP@0.5:0.95 | AP@0.5 D40 | mAP@0.5 sin D10 |
|---|---|---|---|---|---|
| India | Maestro YOLO11m | 0.345 | 0.147 | 0.437 | 0.449 |
| India | Alumnos base | 0.342 ± 0.022 | 0.145 ± 0.006 | 0.397 ± 0.005 | 0.424 ± 0.020 |
| India | Alumnos KD (λ = 1.0) | 0.347 ± 0.008 | 0.147 ± 0.001 | 0.411 ± 0.016 | 0.437 ± 0.012 |
| Japón | Maestro YOLO11m | 0.571 | 0.277 | — | — |
| Japón | Alumnos base | 0.553 ± 0.001 | 0.262 ± 0.001 | — | — |
| Japón | Alumnos KD (λ = 1.0) | 0.551 ± 0.004 | 0.263 ± 0.004 | — | — |

- **India:** variabilidad entre semillas alta en los alumnos base (4 puntos de mAP@0.5), en parte por D10 (9
  instancias en val). La KD mejora levemente al alumno, sobre todo en D40, y reduce mucho esa variabilidad.
- **Japón:** el maestro supera a los alumnos por ~2 puntos; la KD no mejora al alumno ni reduce su variabilidad.
- Todas las corridas convergieron sin NaN (alumnos India ~2.7 h base y ~6.3 h KD; Japón ~3.8 h base y 8.6–8.9 h KD).

### Fase 4a — Destilación CWD

`src/train/cwd.py` implementa **Channel-Wise Distillation** (Shu et al., ICCV 2021) como subclase del
`DetectionTrainer` de Ultralytics; la fórmula está adaptada de MMRazor (commit `0919f69`). No se usa la KD integrada
de Ultralytics (`distill_model`).

- Se destilan las tres entradas de la cabeza de detección (P3, P4, P5). El maestro está congelado (`eval()`, sin
  gradientes, con autocast) y ve el mismo batch aumentado que el alumno.
- Convoluciones 1×1 (adaptadores) llevan los canales del alumno (64/128/256) a los del maestro (256/512/512). Se
  entrenan con el alumno, pero **nunca se guardan en best.pt** ni se exportan.
- Pérdida: **L = L_det + λ·L_CWD**, con τ = 1. `results.csv` registra L_CWD por época (`train/cwd`).
- `check_kd` verifica que L_CWD baja, que el best.pt del alumno KD tiene exactamente los mismos tensores que el del
  base y que los ONNX exportados tienen el mismo número de parámetros. Pasó en las 6 corridas KD finales.

### Fase 4b — Piloto de λ

3 alumnos KD cortos (λ ∈ {0.5, 1.0, 2.0}, semilla 0, 50 épocas); se elige el λ con mayor mAP@0.5:0.95 en
validación. `bash scripts/pilot_lambda.sh` entrena los 3 y ejecuta `src/train/select_lambda.py`.

| λ | L_CWD época 1 → 50 (IN / JP) | λ·L_CWD sobre L_det (IN / JP) | val mAP@0.5:0.95 (IN / JP) |
|---|---|---|---|
| 0.5 | 1.46 → 0.47 / 1.41 → 0.40 | 4 % / 4 % | 0.134 / 0.242 |
| **1.0** | 1.42 → 0.41 / 1.37 → 0.35 | 8 % / 7 % | **0.144 / 0.250** |
| 2.0 | 1.37 → 0.36 / 1.31 → 0.30 | 14 % / 13 % | 0.130 / 0.246 |

**λ = 1.0** en los dos datasets (`configs/kd.yaml`, `configs/japan/kd.yaml`). Gráficas: `results/figures/pilot_lambda.png`
y `results/japan/figures/pilot_lambda.png`.

### Fase 5 — PTQ

`src/quant/export_all.py` exporta cada modelo y cada precisión por separado desde su best.pt FP32, con el exportador
de Ultralytics: TensorRT FP32/FP16/INT8 y OpenVINO FP32/INT8 (el maestro solo en TensorRT). Antes de exportar
verifica que las 500 imágenes de calibración sean de train.

- Cada engine se construye **una sola vez** y se registra con su hash SHA-256 en `results/tables/engines.csv` (junto
  con las versiones del driver, CUDA, TensorRT y OpenVINO). La evaluación y la eficiencia verifican el hash antes de
  usarlo: `python -m src.quant.engines_registry --verificar`.
- Tamaño de un alumno: TensorRT 12.9 MB (FP32) → 7.5 MB (FP16) → 4.5 MB (INT8); OpenVINO 10.2 → 3.2 MB.
- El INT8 de TensorRT es mixto: 64.8–68.0 % de las capas de cómputo quedan en INT8 en los dos datasets, y el resto en
  FP16 o FP32 (bloque de atención, sigmoide final). `src/quant/engine_layers.py` →
  `results/tables/engine_layers.csv`.

### Fase 5b — PTQ-MO y QAT con NVIDIA ModelOpt

`src/quant/qat.py` (configuración congelada en `configs/qat.yaml`) usa la QAT integrada en Ultralytics
(`train(quantize=8)`, Q/DQ INT8 con ModelOpt) con dos cambios para cumplir D5:

1. La calibración usa las mismas 500 imágenes que la PTQ, **sin aumentación** (Ultralytics usa por defecto 8 lotes
   aumentados de entrenamiento).
2. Antes del ajuste fino se exporta el modelo solo calibrado (**PTQ-MO**) como control, para medir la ganancia de la
   QAT contra su mismo esquema de cuantización.

El ajuste fino (30 épocas, solo L_det también en los alumnos KD) tardó ~1.1 h por alumno en India y 1.5–1.7 h en
Japón. En los dos datasets el mejor punto de validación suele estar en las primeras épocas. Los engines Q/DQ dejan
40–43 % de las capas de cómputo en INT8; TensorRT no recalibra porque las escalas ya vienen en el ONNX.

### Fase 6 — Evaluación en test

`src/eval/evaluate.py` (`configs/eval.yaml`) evalúa en **test** el .pt FP32 y las 45 exportaciones de cada dataset:
letterbox cuadrado 640×640, batch 1, conf 0.001, iou 0.7. Guarda las predicciones (`predictions.json`) y los aciertos
por imagen (`stats_por_imagen.npz`), que reutilizan el ECE (`src/eval/ece.py`) y el bootstrap.

- **Control de consistencia:** el .pt FP32 coincide con TensorRT FP32 en los 7 modelos de cada dataset (máx.
  |Δ mAP@0.5| = 0.0008 en India y 0.0003 en Japón; límite 0.002).
- Salidas: `metrics.csv` (52 filas), `tables/delta_map.csv` y `tables/consistency_pt_vs_trt.csv` en `results/` y
  `results/japan/`.

### Fase 7 — Estadística

`src/eval/bootstrap.py` (`configs/stats.yaml`) aplica D7 tal cual (sección 2.3). Sin remuestreo reproduce la mAP de
Ultralytics (máx. |Δ| = 0.000005 en los dos datasets); ninguna réplica perdió una clase. Distribuciones completas en
`results/bootstrap/` y `results/japan/bootstrap/`. Resultados en la sección 1.2.

### Fase 8 — Eficiencia

`scripts\benchmark.ps1` (PowerShell como administrador) fija el reloj SM de la GPU en 2505 MHz con `nvidia-smi -lgc`,
lanza `scripts/benchmark.sh` en Ubuntu y restablece el reloj al terminar (`configs/bench.yaml`).

- Se miden los 45 engines registrados (hash verificado): batch 1, imgsz 640, 3 repeticiones × (50 calentamientos +
  500 medidas) con imágenes de test precargadas; preproceso, inferencia y postproceso (NMS) por separado.
- **Sistema sin carga:** antes de cada modelo se comprueba que no haya procesos de cómputo en la GPU, que la carga
  efectiva de la GPU sea ≤ 10 % y que la CPU de WSL y de Windows sea ≤ 20 %. Antes de medir se cierran las
  aplicaciones con contexto en la GPU (Steam, navegadores, Docker, etc.) y VS Code.
- **Reloj validado:** cada repetición de GPU vale solo si la mediana del reloj SM está en 2505 ± 50 MHz (el driver
  bajaba el reloj con batch 1 y duplicaba la latencia).
- Salidas: `efficiency.csv` (por modelo) y `efficiency_reps.csv` (por repetición).

Latencia de inferencia por modelo en India (mediana, media ± d.e. de 3 semillas):

| Motor | Precisión | Alumno base | Alumno KD | Maestro 11m | MB (alumno) |
|---|---|---|---|---|---|
| TensorRT (RTX 4060) | FP32 | 1.69 ± 0.01 ms · 587 FPS | 1.68 ± 0.02 ms · 591 FPS | 8.62 ms · 115 FPS | 12.9 |
| | FP16 | 0.87 ± 0.02 ms · 1144 FPS | 0.86 ± 0.01 ms · 1148 FPS | 2.99 ms · 332 FPS | 7.5 |
| | INT8 PTQ | 0.70 ± 0.00 ms · 1413 FPS | 0.71 ± 0.01 ms · 1403 FPS | 1.92 ms · 516 FPS | 4.5 |
| | INT8 PTQ-MO | 0.83 ± 0.03 ms · 1190 FPS | 0.81 ± 0.01 ms · 1216 FPS | — | 4.5 |
| | INT8 QAT | 0.81 ± 0.01 ms · 1224 FPS | 0.82 ± 0.01 ms · 1204 FPS | — | 4.5 |
| OpenVINO (i7-12700KF) | FP32 | 15.2 ± 0.2 ms · 65 FPS | 15.4 ± 0.2 ms · 64 FPS | — | 10.2 |
| | INT8 | 8.2 ± 0.3 ms · 111 FPS | 7.9 ± 0.1 ms · 112 FPS | — | 3.2 |

- Variación entre repeticiones: mediana 0.07 % (máx. 2 %) en GPU; mediana 4 % (máx. 12 %) en CPU.
- La Tabla VIII usa la latencia **media** (D8). En CPU la distribución tiene cola: la media (INT8 8.98 ms, FP32
  15.55 ms → 1.7×) supera a la mediana (≈ 8.0 y 15.3 ms → 1.9×).

### Fase 9 — Tablas y figuras del paper

`python -m src.report.paper_tables` (`configs/report.yaml`) genera, solo a partir de resultados ya calculados, las
tablas de `paper/main.tex` en `results/tables/paper/`. Cada tabla se guarda en CSV, en Markdown y como filas LaTeX
(`.tex`) listas para pegar entre `\midrule` y `\bottomrule`.

| Archivo | Tabla del paper | Fuente |
|---|---|---|
| `tabla_III_particion` | III. Partición | `dataset_stats.csv` (IN y JP) |
| `tabla_V_fp32` | V. Desempeño en FP32 | `metrics.csv`, TensorRT FP32 (IN y JP) |
| `tabla_VI_cuantizacion` | VI. Pérdida por cuantización y calibración (GPU) | `delta_map.csv` y `metrics.csv` (IN y JP) |
| `tabla_VII_contrastes` | VII. Hipótesis por pregunta | `hypothesis_tests.csv` (IN y JP) |
| `tabla_VIII_eficiencia` | VIII. Eficiencia de los alumnos | `efficiency.csv` (solo IN) |

Figuras: `results/figures/map_vs_cuantizacion.{png,pdf}` (India), `results/japan/figures/map_vs_cuantizacion.{png,pdf}`
(Japón) y `results/figures/activaciones_maestro_alumno.{png,pdf}`.

---

## 7. Exploraciones y análisis de sensibilidad

### 7.1 Sensibilidad de la PTQ INT8 al conjunto de calibración (D4, India)

`python -m src.quant.sensibilidad_calib` (configuración `configs/sensibilidad_calib.yaml`). Se recalibraron
`base_s0` y `kd_s0` con dos conjuntos adicionales de 500 imágenes de train (semillas 43 y 44, mismas reglas; comparten
51 y 47 imágenes con el original) y se evaluaron en test con el protocolo D6. Tabla:
`results/tables/sensibilidad_calibracion.csv`.

| Motor | Modelo | ΔmAP@0.5 (conjunto 42 / 43 / 44) | Rango | ECE (42 / 43 / 44) |
|---|---|---|---|---|
| TensorRT | base_s0 | 0.039 / 0.040 / 0.032 | 0.007 | 0.088 / 0.107 / 0.082 |
| TensorRT | kd_s0 | 0.024 / 0.029 / 0.031 | 0.007 | 0.081 / 0.058 / 0.115 |
| OpenVINO | base_s0 | 0.012 / 0.005 / 0.006 | 0.007 | 0.070 / 0.076 / 0.080 |
| OpenVINO | kd_s0 | −0.004 / 0.003 / 0.000 | 0.006 | 0.107 / 0.091 / 0.092 |

- La pérdida de ~3 puntos de la PTQ implícita de TensorRT no depende del conjunto de calibración.
- La ventaja del KD en pérdida (base − KD) conserva el signo, pero va de +0.015 a +0.001 en TensorRT: la variación
  por calibración es del mismo orden que el efecto de la KD.
- El ECE es aún más sensible (0.058–0.115 en `kd_s0`), y TensorRT deja en INT8 entre el 64.8 y el 71.3 % de las
  capas de cómputo según el conjunto.

### 7.2 Otras exploraciones (en validación, sin ver test)

| Script | Pregunta | Resultado |
|---|---|---|
| `scripts/exploracion/explora_teacher_l.py` | ¿Cabe y cuánto cuesta un maestro YOLO11l? | 143 s/época y 5.3 GB; motivó la Fase 2b |
| `scripts/exploracion/ptq_check.py` | ¿La PTQ INT8 degrada a los alumnos base? | Sí, en 3/3 semillas: −3.1 puntos de mAP@0.5 (−9.5 %), −4.3 en D40 y −3.9 de recall; la precisión sube. FP16 no pierde nada |
| `scripts/exploracion/teacher_int8_diag.py` | ¿Por qué colapsan las confianzas del maestro en TensorRT INT8? | Valores extremos en las activaciones de su cabeza (máx/p99.99 hasta 37, frente a ≤ 2.4 en los alumnos) arruinan la escala MinMax; con OpenVINO/NNCF el maestro no pierde nada. Figura `results/figures/activaciones_maestro_alumno.png` |

Uso: `PYTHONPATH=. python scripts/exploracion/<script>.py`.

**Hallazgo metodológico de `ptq_check`:** evaluar el best.pt con la validación por defecto de Ultralytics (letterbox
rectangular, `rect=True`) da 1–2 puntos más de mAP que un engine TensorRT con entrada fija de 640×640, por el
preprocesado y no por la cuantización. Por eso D6 fija **letterbox cuadrado (`rect=False`) y batch 1 para todos los
modelos** y calcula ΔmAP **dentro del mismo motor**; el .pt FP32 con `rect=False` sirve de control de consistencia.

---

## 8. Reproducibilidad, desviaciones y cómputo

- **Semillas:** Python, NumPy y PyTorch se fijan en cada corrida; `deterministic=True`; caché en disco (la caché en
  RAM no es determinista en Ultralytics).
- **Trazabilidad:** cada corrida guarda `args.yaml`, una copia de los yaml usados (`usada_*.yaml`) y `entorno.json`
  (versiones de librerías, GPU y commit de git). Cada engine queda registrado con su hash SHA-256.
- **Test reservado:** maestro, λ, configuración de la QAT y todas las exploraciones se eligieron con validación. El
  test de cada dataset se miró por primera vez en su Fase 6 (India 2026-10-18, Japón 2026-11-25).
- **Reglas fijadas antes de los resultados:** selección del maestro (D2), elección de λ (D3), configuración de la QAT
  (D5) y plan estadístico (D7). Las decisiones de Japón (D9) se confirmaron antes de cualquier resultado de Japón.
- **Desviaciones del protocolo:** 13 registradas en `results/tables/protocol_deviations.csv`, con su motivo y si
  fueron antes o después de ver test (p. ej., letterbox cuadrado para todos los modelos, reloj de la GPU fijado,
  hipótesis exploratorias agregadas tras ver test en India).
- **Bitácora:** [results/LOG.md](results/LOG.md) registra fecha, comando, resultado principal y decisiones de cada
  fase.

**Cómputo** (`results/tables/compute_budget.csv`): **114.5 h de GPU** en total. India ~56 h (incluye el maestro
YOLO11l candidato, pruebas de tiempo y exploraciones) y Japón ~59 h (maestro 5.6 h, alumnos base 11.3 h, piloto de λ
4.5 h, alumnos KD 26.1 h, QAT 9.3 h y exportaciones 2.1 h).

---

## 9. Licencia

El código de este repositorio se distribuye bajo la **GNU Affero General Public License v3.0 (AGPL-3.0)**; el texto
completo está en [LICENSE](LICENSE).

Se eligió AGPL-3.0 porque el proyecto se construye sobre [Ultralytics](https://github.com/ultralytics/ultralytics), que
usa esa misma licencia (por ejemplo, `src/train/cwd.py` extiende su `DetectionTrainer`). En la práctica:

- Cualquiera puede usar, estudiar, modificar y ejecutar este código, también para reproducir los experimentos del
  paper.
- Quien distribuya una versión modificada, o la ofrezca como servicio en red, debe publicar su código fuente bajo
  AGPL-3.0.

El repositorio **no incluye** las imágenes ni las anotaciones de RDD2022 (solo las listas de nombres de archivo en
`data/splits/`). El conjunto de datos se obtiene de su fuente original y está sujeto a su propia licencia.

## 10. Créditos y referencias

Si usas este código, cita el paper asociado (referencia por publicar) y las obras en las que se apoya:

- **Conjunto de datos RDD2022.** D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal y Y. Sekimoto, "RDD2022: A
  multi-national image dataset for automatic road damage detection", arXiv:2209.08538, 2022.
  <https://github.com/sekilab/RoadDamageDetector>
- **Ultralytics YOLO11** (AGPL-3.0). G. Jocher y J. Qiu, *Ultralytics YOLO11*, 2024.
  <https://github.com/ultralytics/ultralytics>
- **Channel-Wise Distillation (CWD).** C. Shu, Y. Liu, J. Gao, Z. Yan y C. Shen, "Channel-wise knowledge distillation
  for dense prediction", en *Proc. IEEE/CVF ICCV*, 2021.
- **MMRazor** (Apache-2.0), de OpenMMLab: implementación de referencia de CWD adaptada en `src/train/cwd.py` (commit
  `0919f692878fe0037ff94bc90e46eed721c64a39`). <https://github.com/open-mmlab/mmrazor>
- **NVIDIA TensorRT Model Optimizer (ModelOpt):** cuantización explícita Q/DQ para la PTQ-MO y la QAT.
  <https://github.com/NVIDIA/TensorRT-Model-Optimizer>
- **Estratificación iterativa multietiqueta.** K. Sechidis, G. Tsoumakas e I. Vlahavas, "On the stratification of
  multi-label data", en *ECML PKDD*, 2011; implementación
  [iterative-stratification](https://github.com/trent-b/iterative-stratification).
- **Bootstrap.** B. Efron y R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
