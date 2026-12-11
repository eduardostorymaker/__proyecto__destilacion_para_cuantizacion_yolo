# Destilación de conocimiento vs. pérdida por cuantización en YOLO (detección de daños viales)

Código, configuración y resultados del estudio (paper IEEE en preparación) que evalúa si la **destilación de
conocimiento** protege a un detector YOLO ligero (YOLO11n) de la **pérdida por cuantización a INT8**, con
cuantización post-entrenamiento (PTQ) y con entrenamiento consciente de la cuantización (QAT), en dos subconjuntos de
RDD2022: **India** y **Japón** (réplica).

> **En una frase:** la destilación no protegió al YOLO11n de la cuantización INT8; lo que decidió cuánto se pierde fue
> el esquema de cuantización.

**Estado (2026-12-09):** pipeline completo en los dos datasets (India: Fases 0–9; Japón: J1–J9), 114.5 h de GPU.

## Contenido

1. [Problemática y objetivos](#1-problemática-y-objetivos)
2. [Estructura del proyecto](#2-estructura-del-proyecto)
3. [Pipeline](#3-pipeline)
4. [Metodología](#4-metodología)
5. [Consideraciones en cada etapa](#5-consideraciones-en-cada-etapa)
6. [Hiperparámetros](#6-hiperparámetros)
7. [Resultados](#7-resultados)
8. [Conclusiones](#8-conclusiones)
9. [Entorno, instalación y ejecución](#9-entorno-instalación-y-ejecución)
10. [Reproducibilidad, desviaciones y cómputo](#10-reproducibilidad-desviaciones-y-cómputo)
11. [Licencia](#11-licencia)
12. [Créditos y referencias](#12-créditos-y-referencias)

---

## 1. Problemática y objetivos

### 1.1 Problemática

- La inspección vial automática con detectores YOLO es viable en dispositivos de borde (celulares, cámaras
  embarcadas), pero para eso los modelos deben ser **pequeños y rápidos**.
- La **cuantización a INT8** reduce el tamaño a la cuarta parte y acelera la inferencia, pero **degrada la
  precisión**, y los detectores son más sensibles que los clasificadores. Además, puede alterar la **calibración** de la
  confianza (cuánto se puede creer en el porcentaje que muestra cada caja).
- La **destilación de conocimiento** (un maestro grande enseña a un alumno pequeño) mejora a los modelos compactos y,
  en clasificación, ayuda a las redes de baja precisión. Por eso es razonable esperar que un alumno destilado tolere
  mejor la cuantización.
- **Brecha:** en detección de daños viales, destilación y cuantización se han estudiado por separado. Ningún trabajo
  compara cómo se cuantiza un detector destilado frente a uno no destilado, ni evalúa la QAT. El antecedente más
  cercano, fuera del dominio (Karjol y Hanna, 2026, preprint), no encontró que la destilación redujera la pérdida, con
  una sola corrida y solo PTQ.

### 1.2 Objetivos, preguntas e hipótesis

**Objetivo general:** evaluar si la destilación de conocimiento mejora el desempeño y la calibración de un YOLO11n
cuantizado a INT8 con PTQ y QAT, y si reduce su pérdida respecto de la versión FP32, en la detección de daños viales.

| OE | Objetivo específico | Pregunta | Hipótesis (estadístico D) | Tipo |
|---|---|---|---|---|
| OE1 | Entrenar YOLO11n con y sin destilación (maestro YOLO11m) y comparar en FP32 | **P1.** ¿La destilación mejora al alumno en FP32? | H1: mAP destilado − base, FP32 | exploratoria |
| OE2 | Cuantizar ambos alumnos a INT8 (PTQ y QAT) y comparar su mAP cuantizada y su pérdida | **P2.** ¿El destilado cuantizado supera al base cuantizado con el mismo método? | H2a (PTQ), H2b (QAT): mAP destilado − base | exploratoria |
| OE2 | (mismo) | **P3.** ¿La destilación reduce la pérdida de mAP por cuantización? | H3a (PTQ), H3b (QAT): pérdida base − pérdida destilado | **confirmatoria** |
| OE3 | Evaluar si el destilado está mejor calibrado tras cuantizar y si se deteriora menos | **P4.** ¿El destilado cuantizado está mejor calibrado? | H4a (PTQ), H4b (QAT): ECE base − ECE destilado · H4c, H4d: deterioro del ECE | H4a–b **confirmatorias**; H4c–d exploratorias |
| OE4 | Determinar si el destilado con PTQ no es inferior al base con QAT | **P5.** ¿Destilado + PTQ alcanza a base + QAT? | H5: mAP (destilado + PTQ) − (base + QAT), no inferioridad con δ = 0.010 | **confirmatoria** |
| OE5 | Medir la eficiencia en GPU y CPU | — | Descriptivo (latencia, FPS, MB) | — |

- **Convención de signo:** D > 0 favorece siempre al alumno destilado.
- P2 y P3 separan dos formas en que la destilación podría ayudar: por **nivel** tras cuantizar o por **robustez**
  (menor pérdida). Se cumple **H2 = H1 + H3**.
- Familia confirmatoria: H3a, H3b, H4a, H4b y H5 (α = 0.05, corrección de Holm), analizada **por separado en cada
  dataset**; la coincidencia entre datasets se reporta de forma descriptiva.

---

## 2. Estructura del proyecto

Solo lo que está versionado en este repositorio. Los datos (RDD2022), los pesos, las exportaciones (`runs/`) y el
borrador del paper no se suben. Las carpetas marcadas con **◀** son las que hay que mirar para ver los resultados.

```
Codigo/
├── README.md                       esta guía
├── CLAUDE.md                       diseño experimental completo (D1–D9) y reglas del proyecto
├── LICENSE                         AGPL-3.0
├── requirements.txt                dependencias directas con versión fija
├── requirements.lock.txt           entorno completo congelado
├── analisis_breve.md, analisis_extendido.md, fundamentos_experimentales.md   discusión y fundamentos
├── presentacion*.md                guiones de las presentaciones (primer avance y final)
│
├── notebooks/                                                         ◀ NOTEBOOKS
│   ├── pruebas_modelos.ipynb       todas las pruebas sobre los modelos entrenados (Parte A India, Parte B Japón)
│   ├── umbral_confianza.ipynb      umbral de confianza y NMS de operación de cada alumno
│   └── resnet.ipynb                experimento aparte: detector YOLO con backbone ResNet-18 (India y Japón)
│
├── results/                                                           ◀ RESULTADOS (India)
│   ├── LOG.md                      bitácora: fecha, comando, resultado y decisiones de cada fase
│   ├── metrics.csv                 métricas de las 52 evaluaciones en prueba (mAP, AP por clase, P, R, ECE)
│   ├── tables/                     tablas por fase: hypothesis_tests, exploratory, delta_map, efficiency,
│   │   │                           dataset_stats, data_audit, engines (hashes), protocol_deviations, compute_budget, ...
│   │   ├── paper/                  tablas del paper en CSV, Markdown y LaTeX (India y Japón)
│   │   └── analisis_clases/        AP, P, R, F1, matrices de confusión y tipos de error por clase
│   ├── figures/                    figuras del paper (pipeline, mAP vs. cuantización, activaciones, umbral)
│   │   ├── presentacion/           figuras de la presentación parcial
│   │   └── presentacion_final/     figuras de la presentación final (hipótesis, clases, confusión)
│   ├── bootstrap/                  distribuciones bootstrap completas (.npy) de cada estadístico
│   └── japan/                                                         ◀ RESULTADOS (Japón)
│       ├── metrics.csv             mismos nombres de archivo que India
│       ├── tables/                 incluye analisis_clases/
│       ├── figures/
│       └── bootstrap/              solo meta.json (las distribuciones .npy de Japón no se versionan)
│
├── configs/                        TODA la configuración (nada fijo dentro del código)
│   ├── data_prep.yaml              preparación de datos (clases, limpieza, partición, calibración)
│   ├── data.yaml, calib.yaml       dataset YOLO y 500 imágenes de calibración (generados, no editar)
│   ├── train.yaml, kd.yaml         hiperparámetros de maestros y alumnos; destilación CWD (maestro, τ, λ, piloto)
│   ├── quant.yaml, qat.yaml        PTQ (modelos y exportación) y QAT (configuración congelada)
│   ├── eval.yaml, stats.yaml       evaluación en prueba (D6) y estadística (D7)
│   ├── bench.yaml                  eficiencia (D8)
│   ├── report.yaml, figuras_hipotesis.yaml, analisis_clases.yaml, prisma.yaml   tablas y figuras
│   ├── umbral_confianza.yaml       umbral de confianza y NMS de operación (análisis posterior)
│   ├── timing.yaml, exploracion_ptq.yaml, sensibilidad_calib.yaml, calib_s43/s44.yaml   exploraciones
│   ├── resnet/                     experimento ResNet-18: arquitectura (yolo_resnet18.yaml) y protocolo
│   └── japan/                      los mismos archivos para Japón (solo cambian las rutas)
├── data/
│   └── splits/                     listas train/val/test/calib de India; japan/ para Japón
├── src/
│   ├── data/                       prepare_dataset (conversión, limpieza, partición, auditoría), dataset_stats
│   ├── train/                      train_teacher, train_student, cwd (destilación), check_kd, select_lambda, timing_test
│   ├── quant/                      export_all (PTQ), qat, engines_registry (SHA-256), engine_layers, sensibilidad_calib
│   ├── eval/                       evaluate (mAP, consistencia), ece, bootstrap (D7)
│   ├── bench/                      benchmark (D8)
│   ├── report/                     paper_tables, compute_budget y figuras (pipeline, hipótesis, clases, detecciones, PRISMA)
│   └── utils/                      configuración, selección de dataset, semillas y versiones
└── scripts/                        lanzadores .sh/.ps1, setup_wsl.sh, check_env.py y exploracion/
```

- **Dónde está cada resultado:** hipótesis en `results/tables/hypothesis_tests.csv`; métricas de cada modelo en
  `results/metrics.csv`; tablas del paper en `results/tables/paper/`; Japón en `results/japan/` con los mismos nombres.
- **Nombres de corridas:** `{rol}_{kd|base}_s{semilla}`, por ejemplo `student_kd_s1`. Maestros: `teacher_s0`
  (YOLO11m) y `teacher_l_s0` (YOLO11l, candidato descartado).
- **Japón:** todos los scripts aceptan `--dataset japan` (por defecto `india`): leen `configs/japan/` y escriben en
  `results/japan/` con los mismos nombres de archivo.
- **Aplicación web** (detección en el navegador con los 12 alumnos en ONNX): repositorio aparte,
  `../aplicacion_destilacion_yolo`.

---

## 3. Pipeline

![Pipeline del estudio](results/figures/pipeline.png)

Seis bloques, idénticos en India y Japón:

1. **Datos:** limpieza, partición 70/15/15 estratificada y 500 imágenes de calibración de train.
2. **Entrenamiento:** maestro YOLO11m; 3 alumnos YOLO11n base (solo pérdida de detección) y 3 destilados
   (detección + CWD), semillas 0, 1 y 2 → 7 modelos FP32.
3. **Cuantización**, por separado desde cada best.pt: TensorRT (FP32, FP16, INT8 PTQ), OpenVINO (FP32, INT8) y
   ModelOpt (INT8 PTQ-MO e INT8 QAT) → 45 modelos con hash SHA-256.
4. **Evaluación** en prueba con el mismo protocolo → 52 evaluaciones (45 + 7 `.pt` de control).
5. **Estadística:** bootstrap pareado, 5 contrastes confirmatorios con Holm y 5 exploratorios.
6. **Eficiencia:** latencia, FPS y tamaño en GPU y CPU.

Comandos, en WSL, desde la raíz y con el venv activado. Para Japón se agrega `--dataset japan` (Fase 1:
`--config configs/japan/data_prep.yaml`; piloto: `bash scripts/pilot_lambda.sh japan`).

| Fase | Qué hace | Comando (India) | Horas GPU IN / JP |
|---|---|---|---|
| 0 | Entorno | `bash scripts/setup_wsl.sh` · `python scripts/check_env.py` | — |
| 1 | Datos, limpieza, partición, auditoría | `python -m src.data.prepare_dataset` · `python -m src.data.dataset_stats` | — |
| 1b | Pruebas de tiempo (AMP frente a FP32) | `bash scripts/fase1b_tiempos.sh` | 0.9 / — |
| 2 | Maestro YOLO11m (2b: YOLO11l, solo India) | `bash scripts/train_teacher.sh` (`--rol maestro_l`) | 12.3 / 5.6 |
| 3 | Alumnos base, semillas 0–2 | `for s in 0 1 2; do bash scripts/train_student.sh --kd off --seed $s; done` | 8.2 / 11.3 |
| 4a | Prueba de humo y verificación de la destilación | `bash scripts/train_student.sh --kd on --seed 0 --humo` · `python -m src.train.check_kd` | minutos |
| 4b | Piloto de λ y alumnos destilados, semillas 0–2 | `bash scripts/pilot_lambda.sh` · `for s in 0 1 2; do bash scripts/train_student.sh --kd on --seed $s; done` | 22.0 / 30.6 |
| 5 | PTQ: TensorRT y OpenVINO (33 exportaciones) | `bash scripts/export_all.sh` | 1.4 / 1.3 |
| 5b | PTQ-MO y QAT con ModelOpt (12 exportaciones) | `bash scripts/qat.sh` | 7.1 / 10.1 |
| 6 | Evaluación en prueba (52 evaluaciones) | `bash scripts/evaluate.sh` | < 1 |
| 7 | Estadística (bootstrap, Holm) | `python -m src.eval.bootstrap` | CPU, ~50 min |
| 8 | Eficiencia (PowerShell como administrador) | `powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1` | ~20 min |
| 9 | Tablas y figuras del paper | `python -m src.report.paper_tables` | segundos |

- **Reanudables:** `export_all.sh`, `qat.sh`, `evaluate.sh` y `benchmark.ps1 --reanudar` continúan con lo que falte.
- **Presupuesto de cómputo:** `python -m src.report.compute_budget` → `results/tables/compute_budget.csv`.

---

## 4. Metodología

### 4.1 Datos

- **Fuente:** el `train` oficial de RDD2022 de India y de Japón (su test oficial no tiene etiquetas). De ahí salen
  entrenamiento, validación y prueba.
- **Clases:** D00 (grieta longitudinal), D10 (grieta transversal), D20 (piel de cocodrilo) y D40 (bache).
- **Limpieza**, en este orden y con cada conteo registrado: (1) se eliminan solo las cajas de otras clases; (2) las
  cajas fuera de la imagen se recortan a los bordes; (3) se eliminan las cajas de menos de 1 px; (4) se deja una de
  cada caja duplicada; (5) se eliminan solo las imágenes ilegibles (ninguna); (6) las imágenes sin cajas se conservan
  como fondo. Auditoría en `results/tables/data_audit.csv` y `results/japan/tables/data_audit.csv`.
- **Partición:** 70/15/15 con estratificación iterativa multietiqueta (Sechidis et al., 2011) sobre la presencia por
  imagen de las 4 clases y el fondo; semilla 42.
- **Calibración INT8:** 500 imágenes de train, estratificadas por clase, semilla 42; nunca se calibra con validación
  ni prueba. Son las mismas para todos los modelos y para la QAT.

| Partición | Imágenes | D00 | D10 | D20 | D40 | Fondo (imágenes) |
|---|---|---|---|---|---|---|
| IN: entrenamiento | 5 396 | 1 097 | 50 | 1 417 | 2 241 | 3 138 |
| IN: validación | 1 144 | 231 | 9 | 304 | 482 | 673 |
| IN: prueba | 1 166 | 227 | 9 | 300 | 464 | 672 |
| JP: entrenamiento | 7 346 | 2 833 | 2 794 | 4 354 | 1 560 | 1 824 |
| JP: validación | 1 595 | 611 | 594 | 919 | 322 | 391 |
| JP: prueba | 1 565 | 605 | 591 | 925 | 361 | 391 |

| | India | Japón |
|---|---|---|
| Imágenes totales | 7 706 | 10 506 |
| Imágenes de fondo | 58.2 % | 24.8 % |
| Clase dominante | D40 bache (47 % de las instancias) | D20 (38 %) |
| Tamaño de imagen | 720×720 | 600×600, 540×540 y 1024×1024 |

### 4.2 Entrenamiento

- **Maestro:** YOLO11m con pesos COCO, una corrida (semilla 0). En India se entrenó además un YOLO11l candidato.
- **Alumnos:** YOLO11n con pesos COCO, 3 semillas (0, 1, 2) por grupo. Base y destilado usan **exactamente los mismos
  hiperparámetros**; la única diferencia es la pérdida de destilación. Se usa el best.pt elegido por el fitness de
  Ultralytics en validación.

### 4.3 Destilación (CWD)

- **Channel-Wise Distillation** (Shu et al., ICCV 2021), implementada en `src/train/cwd.py` como subclase del
  `DetectionTrainer` de Ultralytics (fórmula adaptada de MMRazor, commit `0919f69`).
- Se destilan las tres entradas de la cabeza de detección (P3, P4, P5). El maestro está congelado (`eval()`, sin
  gradientes) y ve el mismo batch aumentado que el alumno.
- Convoluciones 1×1 (adaptadores) llevan los canales del alumno (64/128/256) a los del maestro (256/512/512); se
  entrenan con el alumno y **no se guardan en best.pt** ni se exportan.
- Pérdida: **L = L_det + λ·L_CWD**, con τ = 1 y λ elegido por un piloto en validación.
- `check_kd` verifica que L_CWD baja y que el best.pt destilado tiene los mismos tensores que el base.

### 4.4 Cuantización post-entrenamiento (PTQ)

- Cada precisión se genera **por separado** desde el best.pt FP32 (no hay FP32 → FP16 → INT8).
- **GPU (RTX 4060, TensorRT 10.16):** FP32, FP16 e INT8 con el exportador de Ultralytics 8.4.164 tal cual
  (calibración implícita MinMax). Se llama **PTQ implícita**.
- **CPU (i7-12700KF, OpenVINO 2026.4):** FP32 e INT8 con NNCF.
- El maestro se cuantiza solo en TensorRT (FP16 e INT8), como referencia.

### 4.5 PTQ-MO y QAT (NVIDIA ModelOpt)

- Cuantización **explícita** Q/DQ INT8: pesos por canal, activaciones por tensor, calibrador "max".
- Por cada alumno: (1) se insertan los cuantizadores y se calibra con las 500 imágenes; (2) ese modelo sin ajuste
  fino se exporta como control (**PTQ-MO**); (3) ajuste fino de 30 épocas con solo la pérdida de detección (**QAT**);
  (4) ONNX con Q/DQ → TensorRT INT8.
- PTQ-MO permite separar qué parte de la ganancia de la QAT viene del esquema de cuantización y qué parte del ajuste
  fino.

### 4.6 Evaluación y métricas

- Siempre en **prueba**, con letterbox cuadrado 640×640, batch 1, conf 0.001, IoU de NMS 0.7 (`src/eval/evaluate.py`).
- **Métricas:** mAP@0.5 (principal), mAP@0.5:0.95, AP por clase, precisión y recall (punto de máximo F1).
- **Pérdida por cuantización:** ΔmAP = mAP FP32 − mAP cuantizado, **dentro del mismo motor** (TensorRT FP32 frente
  a TensorRT cuantizado; OpenVINO FP32 frente a OpenVINO INT8).
- **ECE** (calibración): detecciones con confianza ≥ 0.25, emparejadas de mayor a menor confianza con cajas reales
  por IoU ≥ 0.5; correcta si coincide la clase; 15 intervalos de igual ancho. ΔECE = ECE INT8 − ECE FP32.
- **Control de consistencia:** el `.pt` FP32 debe coincidir con TensorRT FP32 (|Δ mAP@0.5| < 0.002).
- **Sensibilidad:** mAP sin D10 (3 clases).

### 4.7 Análisis estadístico

- **Bootstrap pareado:** B = 1 000 remuestreos de las imágenes de prueba (semilla 42), con los mismos índices para
  todos los modelos. Cada diferencia se calcula por semilla (base_s frente a destilado_s) y se promedia sobre las 3.
- **Valor p** (bootstrap centrado, Efron y Tibshirani, 1993), solo en las confirmatorias:
  - bilateral: p = (1 + #{ |D\*_b − D_obs| ≥ |D_obs| }) / (B + 1)
  - H5 (no inferioridad, unilateral): p = (1 + #{ D\*_b − D_obs ≥ D_obs + δ }) / (B + 1)
- **Corrección de Holm** sobre las 5 confirmatorias de cada dataset; se reportan p crudo y ajustado.
- **Intervalos:** IC 95 % por percentiles; H5 usa IC 90 % (no inferioridad si su límite inferior supera −δ).
- **Exploratorias** (H1, H2a, H2b, H4c, H4d): solo IC 95 %, sin valor p.
- **Consistencia entre semillas:** signo de D en cada semilla (descriptivo).

### 4.8 Eficiencia

- Batch 1, 640×640; 3 repeticiones × (50 calentamientos + 500 medidas) por modelo; preproceso, inferencia y
  postproceso (NMS) por separado. Latencia principal = inferencia; FPS = 1000 / latencia media.
- Reloj SM de la GPU fijado en 2505 MHz y sistema sin otra carga. Solo se usan los motores registrados (hash
  verificado).
- Se reporta con India; en Japón solo se verifica que la latencia sea la misma.

### 4.9 Análisis posteriores (descriptivos)

- **Sensibilidad a la calibración** (India): recalibrar `base_s0` y `kd_s0` con dos conjuntos más de 500 imágenes
  (semillas 43 y 44).
- **Análisis por clase:** AP, precisión, recall, F1, matrices de confusión y tipos de error
  (`src/report/analisis_clases.py`).
- **Umbral de confianza y NMS de operación** (`notebooks/umbral_confianza.ipynb`): elegidos en validación por máximo
  F2 macro y medidos una vez en prueba. No cambian ninguna hipótesis.

---

## 5. Consideraciones en cada etapa

| Etapa | Decisión | Por qué |
|---|---|---|
| Datos | No se elimina ninguna imagen; las imágenes sin daños quedan como fondo | Eliminar imágenes cambia la distribución real y sesga la evaluación |
| Datos | D10 se conserva aunque en India tenga solo 9 instancias de prueba | Borrar sus etiquetas convertiría grietas reales en "fondo" y dañaría D00; se reporta la mAP sin D10 como sensibilidad |
| Datos | Datos YOLO en el disco de Linux (`~/datasets`), no en `/mnt/d` | Leer miles de archivos desde el disco de Windows es lento |
| Entrenamiento | AMP (precisión mixta) para todos los modelos | En FP32 el maestro satura los 8 GB y es ~7× más lento. AMP no es cuantización: los pesos quedan en FP32 |
| Entrenamiento | Caché en disco y `deterministic=True` | La caché en RAM de Ultralytics no es determinista |
| Entrenamiento | Alumnos sin parada temprana (300 épocas) | Que base y destilado entrenen exactamente lo mismo |
| Maestro | YOLO11l como candidato, con regla fijada antes del resultado (usarlo solo si supera al 11m en ≥ 0.010 de mAP@0.5:0.95 en validación) | El 11m apenas superaba a los alumnos en India. El 11l no cumplió la regla: el maestro es YOLO11m en ambos datasets |
| Destilación | λ elegido por piloto (0.5, 1.0, 2.0; 50 épocas) en validación, nunca en prueba | Evitar elegir hiperparámetros con el conjunto de prueba |
| Destilación | Los adaptadores 1×1 no se exportan | Que el modelo desplegado sea idéntico en arquitectura al base |
| PTQ | Exportador de Ultralytics tal cual, con TensorRT 10 (no 11) | Representa el uso práctico; TensorRT 11 elimina la calibración implícita |
| PTQ | Ultralytics fijado en 8.4.164 | El calibrador INT8 depende de la versión del exportador |
| PTQ | Cada motor se construye una vez y se registra con su hash SHA-256 | Evaluación y eficiencia usan exactamente los mismos archivos |
| QAT | Calibración con las 500 imágenes sin aumentación (no los 8 lotes aumentados que usa Ultralytics) | Que PTQ y QAT partan de la misma calibración |
| QAT | Control PTQ-MO antes del ajuste fino | Medir la ganancia de la QAT contra su mismo esquema |
| QAT | Ajuste fino sin destilación en ambos alumnos | Aislar el efecto de la destilación del entrenamiento original |
| Evaluación | Letterbox cuadrado (`rect=False`) y batch 1 para todos, incluido el `.pt` | La validación por defecto (`rect=True`) da 1–2 puntos más por el preprocesado, no por la cuantización |
| Evaluación | ΔmAP dentro del mismo motor | Que la pérdida mida solo la cuantización |
| Prueba | El conjunto de prueba de cada dataset se miró por primera vez en su Fase 6 | Todas las elecciones (maestro, λ, QAT, exploraciones) se hicieron en validación |
| Estadística | Plan fijado antes de ver resultados; 5 contrastes confirmatorios con Holm | Controlar el error tipo I. Las exploratorias se agregaron tras ver la prueba de India y antes de Japón (registrado) |
| Eficiencia | Reloj de la GPU fijado en 2505 MHz y cada repetición validada | Con batch 1 el driver bajaba el reloj y duplicaba la latencia |
| Ejecución | Notebooks en Windows: sin TensorRT ni OpenVINO solo se reevalúan los `.pt` | Los motores se construyeron en Linux; las secciones de análisis usan las predicciones oficiales guardadas |

---

## 6. Hiperparámetros

### 6.1 Entrenamiento (común a maestro y alumnos, `configs/train.yaml`)

| Parámetro | Valor | Parámetro | Valor |
|---|---|---|---|
| Pesos iniciales | COCO (yolo11m.pt, yolo11n.pt) | imgsz | 640 |
| Épocas | 300 | batch / nbs | 8 / 64 |
| Optimizador | SGD (explícito) | lr0 / lrf | 0.01 / 0.01 |
| Momentum | 0.937 | weight_decay | 0.0005 |
| warmup_epochs | 3 | cos_lr | False |
| Precisión | AMP | deterministic | True |
| Paciencia | maestro 50; alumnos 300 (sin parada) | Semillas | maestro 0; alumnos 0, 1, 2 |
| workers / cache | 8 / disco | Punto de control | best.pt (fitness en validación) |

**Aumentación** (por defecto de Ultralytics, sin extras): mosaic 1.0 (close_mosaic 10), hsv_h 0.015, hsv_s 0.7,
hsv_v 0.4, translate 0.1, scale 0.5, fliplr 0.5, mixup 0.0.

### 6.2 Destilación (`configs/kd.yaml`)

| Parámetro | Valor |
|---|---|
| Método | CWD sobre P3, P4 y P5 |
| Maestro | YOLO11m (best.pt de cada dataset) |
| τ (temperatura) | 1.0 |
| λ | **1.0** en India y Japón (piloto: 0.5, 1.0, 2.0; semilla 0; 50 épocas) |
| Adaptadores | conv 1×1, 64/128/256 → 256/512/512 canales |

### 6.3 Cuantización (`configs/quant.yaml`, `configs/qat.yaml`)

| Elemento | Valor |
|---|---|
| Exportación | imgsz 640, batch 1, `dynamic=False`, `simplify=True` |
| PTQ TensorRT | FP32 (`half=False`), FP16 (`half=True`), INT8 (`int8=True`, MinMax implícito) |
| PTQ OpenVINO | FP32 e INT8 (NNCF) |
| Calibración | 500 imágenes de train, semilla 42 (`data/splits/calib.txt`) |
| PTQ-MO / QAT | ModelOpt Q/DQ INT8; pesos por canal, activaciones por tensor, calibrador "max" |
| Ajuste fino QAT | 30 épocas, lr0 0.001, lrf 0.01, warmup 0, mosaic 0, solo L_det, resto como 6.1 |

### 6.4 Evaluación, estadística y eficiencia

| Elemento | Valor |
|---|---|
| Evaluación | prueba, imgsz 640, batch 1, conf 0.001, IoU NMS 0.7, `rect=False` |
| ECE | conf ≥ 0.25, IoU ≥ 0.5, 15 intervalos |
| Bootstrap | B = 1 000, semilla 42 |
| α / corrección | 0.05 / Holm (5 contrastes por dataset) |
| Margen de no inferioridad (H5) | δ = 0.010 de mAP@0.5 |
| Eficiencia | batch 1, 640, 3 × (50 + 500), reloj SM 2505 MHz |

### 6.5 Umbral de operación (`configs/umbral_confianza.yaml`)

| Elemento | Valor |
|---|---|
| Rejilla de confianza | 0.05 a 0.90, paso 0.01 |
| Rejilla de NMS | IoU 0.30 a 0.85, paso 0.05; por clase y entre clases |
| Criterio recomendado | máximo F2 macro en validación |
| Estabilidad | bootstrap B = 200 y meseta de ±0.01 |

---

## 7. Resultados

Todo en **prueba**, media ± d.e. de 3 semillas (el maestro tiene una corrida). IN = India, JP = Japón. Las tablas
salen de `python -m src.report.paper_tables` (`results/tables/paper/`).

### 7.1 Desempeño en FP32 (P1)

TensorRT FP32, batch 1.

| Modelo | mAP@0.5 | mAP@0.5:0.95 | AP baches (D40) | Precisión | Recall | ECE |
|---|---|---|---|---|---|---|
| Maestro (IN) | 0.329 | 0.141 | 0.413 | 0.382 | 0.341 | 0.097 |
| Base (IN) | 0.310 ± 0.020 | 0.129 ± 0.007 | 0.378 ± 0.020 | 0.375 ± 0.046 | 0.335 ± 0.021 | 0.088 ± 0.043 |
| Destilado (IN) | 0.316 ± 0.005 | 0.129 ± 0.002 | 0.401 ± 0.012 | 0.373 ± 0.022 | 0.329 ± 0.005 | 0.098 ± 0.044 |
| Maestro (JP) | 0.553 | 0.249 | 0.622 | 0.580 | 0.531 | 0.166 |
| Base (JP) | 0.517 ± 0.002 | 0.231 ± 0.002 | 0.581 ± 0.005 | 0.556 ± 0.015 | 0.510 ± 0.011 | 0.139 ± 0.016 |
| Destilado (JP) | 0.513 ± 0.010 | 0.229 ± 0.004 | 0.546 ± 0.030 | 0.562 ± 0.016 | 0.510 ± 0.001 | 0.139 ± 0.018 |

La destilación da +0.006 de mAP@0.5 en India y −0.004 en Japón: el signo cambia entre datasets. El maestro supera a
los alumnos por poco en India (0.013–0.019) y por el doble en Japón (0.036–0.040).

### 7.2 Pérdida por cuantización y calibración (P2, P3, P4)

ΔmAP@0.5 = FP32 − cuantizado, dentro del mismo motor; ECE del modelo cuantizado. PTQ-MO: ModelOpt sin ajuste fino.

| Modelo | Método | ΔmAP@0.5 (IN) | ECE (IN) | ΔmAP@0.5 (JP) | ECE (JP) |
|---|---|---|---|---|---|
| Maestro | PTQ FP16 | 0.001 | 0.097 | 0.001 | 0.167 |
| Maestro | PTQ INT8 | **0.178** | — ¹ | **0.237** | 0.259 |
| Base | PTQ FP16 | 0.003 ± 0.003 | 0.086 ± 0.042 | 0.000 ± 0.001 | 0.140 ± 0.016 |
| Base | PTQ INT8 | 0.035 ± 0.009 | 0.096 ± 0.056 | 0.022 ± 0.010 | 0.109 ± 0.042 |
| Base | PTQ-MO INT8 | 0.006 ± 0.009 | 0.110 ± 0.047 | 0.006 ± 0.008 | 0.158 ± 0.027 |
| Base | QAT INT8 | 0.006 ± 0.003 | 0.077 ± 0.020 | 0.016 ± 0.005 | 0.088 ± 0.026 |
| Destilado | PTQ FP16 | 0.000 ± 0.001 | 0.098 ± 0.042 | 0.001 ± 0.001 | 0.138 ± 0.017 |
| Destilado | PTQ INT8 | 0.031 ± 0.007 | 0.113 ± 0.065 | 0.018 ± 0.019 | 0.134 ± 0.008 |
| Destilado | PTQ-MO INT8 | 0.013 ± 0.003 | 0.112 ± 0.062 | 0.009 ± 0.006 | 0.148 ± 0.020 |
| Destilado | QAT INT8 | 0.011 ± 0.009 | 0.085 ± 0.032 | 0.010 ± 0.003 | 0.086 ± 0.011 |

¹ Ninguna detección con confianza ≥ 0.25: el ECE no está definido.

- **La PTQ implícita** de TensorRT pierde 1.8–3.5 puntos; **PTQ-MO y QAT**, 0.6–1.6; **FP16**, nada; **OpenVINO
  INT8**, 1.3 o menos (en Japón el destilado incluso gana 0.008).
- **La ganancia de la QAT viene del esquema de ModelOpt, no del ajuste fino:** PTQ-MO ya pierde casi lo mismo.
- **La PTQ implícita vuelve al modelo más conservador:** en India deja de detectar 1 de cada 4 baches (recall de
  baches del base 0.329 → 0.250; del destilado 0.356 → 0.310), con casi la misma precisión. La QAT lo conserva
  (0.341 y 0.352).
- **Calibración:** los modelos son **subconfiados** (en India aciertan el 55 % con confianza media 0.47). La QAT da el
  ECE más bajo (0.077–0.088), sobre todo porque baja la tasa de acierto hacia la confianza.

![mAP vs. método de cuantización, India](results/figures/map_vs_cuantizacion.png)
![mAP vs. método de cuantización, Japón](results/japan/figures/map_vs_cuantizacion.png)

### 7.3 Contrastes de hipótesis (P1–P5)

C: confirmatoria (p ajustado con Holm); E: exploratoria (solo IC). IC 95 %, salvo H5 (IC 90 %).

| P | Hip. | Tipo | D [IC] India | p Holm IN | D [IC] Japón | p Holm JP | ¿Se replica? |
|---|---|---|---|---|---|---|---|
| P1 | H1 | E | +0.006 [−0.014, +0.016] | — | −0.004 [−0.013, +0.007] | — | no |
| P2 | H2a | E | +0.010 [−0.007, +0.019] | — | +0.001 [−0.009, +0.011] | — | no |
| P2 | H2b | E | +0.001 [−0.015, +0.013] | — | +0.002 [−0.007, +0.013] | — | no |
| P3 | H3a | C | +0.004 [−0.007, +0.015] | 1.000 | +0.004 [−0.003, +0.010] | 0.566 | no |
| P3 | H3b | C | −0.005 [−0.020, +0.015] | 1.000 | +0.006 [−0.001, +0.013] | 0.388 | no |
| P4 | H4a | C | −0.016 [−0.031, +0.013] | 1.000 | **−0.025 [−0.035, −0.014]** | **0.005** | no |
| P4 | H4b | C | −0.008 [−0.027, +0.014] | 1.000 | +0.003 [−0.006, +0.015] | 0.655 | no |
| P4 | H4c | E | −0.007 [−0.031, +0.021] | — | −0.025 [−0.034, −0.015] | — | no |
| P4 | H4d | E | +0.001 [−0.027, +0.018] | — | +0.003 [−0.006, +0.014] | — | no |
| P5 | H5 | C | −0.019 [−0.033, −0.009] | 1.000 | −0.005 [−0.014, +0.004] | 0.566 | no |

- El **único contraste significativo** (H4a, Japón) va **en contra** de la destilación, y se debe a que la PTQ redujo
  el ECE de dos alumnos base (0.143 → 0.079 y 0.153 → 0.091) y aumentó el del tercero.
- **H2 = H1 + H3:** la ventaja del destilado tras la PTQ en India (0.010) es la que ya tenía en FP32 (0.006) más una
  pérdida algo menor (0.004).
- Detalle (p crudo, signos y D por semilla): `results/tables/hypothesis_tests.csv` y
  `results/japan/tables/hypothesis_tests.csv`.

![Contrastes de hipótesis](results/figures/presentacion_final/bosque_hipotesis.png)

### 7.4 El maestro colapsa con la PTQ implícita

El maestro YOLO11m pasa de 0.329 a 0.151 de mAP@0.5 en India (0.553 → 0.316 en Japón) con la PTQ implícita, sin
perder nada con FP16 ni con OpenVINO. La causa son **valores extremos en las activaciones de su cabeza**: en la peor
capa el máximo es 474 frente a un percentil 99.99 de 12.8 (cociente 37; en los alumnos ≤ 2.4). La calibración MinMax
fija la escala con ese máximo y los valores normales quedan en 3–4 niveles de INT8. La fragilidad depende de las
activaciones y del calibrador, no del tamaño del modelo.

![Activaciones del maestro y del alumno](results/figures/activaciones_maestro_alumno.png)

### 7.5 Sensibilidad al conjunto de calibración (India, semilla 0)

| | Conjunto 42 (original) | Conjunto 43 | Conjunto 44 |
|---|---|---|---|
| Pérdida mAP@0.5 · base | 0.039 | 0.040 | 0.032 |
| Pérdida mAP@0.5 · destilado | 0.024 | 0.029 | 0.031 |
| Diferencia base − destilado | 0.015 | 0.011 | 0.001 |
| ECE · destilado | 0.081 | 0.058 | 0.115 |

La pérdida de la PTQ implícita es estable (es real), pero la ventaja del destilado casi desaparece según el conjunto:
la variación por calibración es del mismo orden que el efecto de la destilación.

### 7.6 Eficiencia (India)

Media de los 6 alumnos; la destilación no cambia la eficiencia (misma arquitectura).

| Plataforma | Precisión | Tamaño (MB) | Latencia (ms) | FPS |
|---|---|---|---|---|
| RTX 4060 · TensorRT | FP32 | 12.9 | 1.70 ± 0.01 | 589 |
| RTX 4060 · TensorRT | FP16 | 7.5 | 0.87 ± 0.01 | 1 146 |
| RTX 4060 · TensorRT | INT8 (PTQ) | 4.5 | **0.71 ± 0.01** | 1 408 |
| RTX 4060 · TensorRT | INT8 (PTQ-MO) | 4.5 | 0.83 ± 0.02 | 1 202 |
| RTX 4060 · TensorRT | INT8 (QAT) | 4.5 | 0.82 ± 0.01 | 1 214 |
| i7-12700KF · OpenVINO | FP32 | 10.2 | 15.55 ± 0.15 | 64 |
| i7-12700KF · OpenVINO | INT8 (PTQ) | 3.2 | **8.98 ± 0.15** | 111 |

INT8 es **2.4× más rápido en GPU y 1.7× en CPU**. La cuantización explícita (PTQ-MO, QAT) cuesta un 16–17 % más de
latencia (~0.1 ms). En Japón la latencia difirió de la de India menos de 6 % (TensorRT ≤ 2 %).

### 7.7 Umbral de confianza y NMS de operación

Elegidos en validación por máximo F2 macro (el recall pesa 4 veces más: un daño no detectado cuesta más que una falsa
alarma). Par elegido: confianza 0.05–0.14 e IoU de NMS 0.40–0.55 (meseta ancha, 0.30–0.60), casi siempre entre
clases. En prueba, media de los 6 alumnos, al pasar del 0.25 del estudio al par elegido:

| | India | Japón |
|---|---|---|
| F2 macro | 0.316 → 0.375 | 0.493 → 0.578 |
| Recall de baches | 0.343 → 0.490 | 0.506 → 0.647 |
| Precisión de baches | 0.570 → 0.409 | 0.641 → 0.472 |

El F2 mejora en los 12 alumnos. Es la configuración por defecto de la aplicación web.

---

## 8. Conclusiones

**Respuesta a las preguntas.** En India y Japón, la destilación por canales:

| P | Pregunta | Respuesta | Dato clave (India · Japón) |
|---|---|---|---|
| P1 | ¿Mejora al alumno en FP32? | No de forma consistente | +0.006 · −0.004 de mAP@0.5 |
| P2 | ¿El destilado cuantizado supera al base cuantizado? | No claramente | PTQ: +0.010 · +0.001; QAT: +0.001 · +0.002 (IC con el 0) |
| P3 | ¿Reduce la pérdida por cuantización? | No | Con PTQ pierde 0.004 menos en ambos, sin significancia |
| P4 | ¿Mejora la calibración? | No | Único resultado significativo (H4a Japón) en contra |
| P5 | ¿Destilado + PTQ alcanza a base + QAT? | No | −0.019 [−0.033, −0.009] · −0.005 [−0.014, +0.004] |

**Ningún efecto se replicó entre los dos datasets.** Lo decisivo fue el **esquema de cuantización**, no la
destilación.

**Recomendaciones para el despliegue:**

1. **GPU:** cuantizar con ModelOpt (Q/DQ explícito): pérdida de 0.6–1.6 puntos en lugar de 1.8–3.5, a cambio de
   +16–17 % de latencia.
2. **CPU:** OpenVINO INT8, 1.7× más rápido sin pérdida relevante.
3. **Verificar la PTQ de cada modelo** (p. ej., cociente máximo / percentil 99.99 de sus activaciones): puede fallar
   por valores extremos, como el maestro.
4. **Vigilar el recall de los baches** del modelo cuantizado: es el error más costoso en inspección vial.
5. **Ajustar el umbral de confianza sobre el modelo INT8:** el de FP32 no se transfiere.
6. **Comparar con varias semillas:** la variación entre entrenamientos es del mismo orden que los efectos estudiados.

**Limitaciones:** maestro con poca ventaja sobre los alumnos (sobre todo en India); la variación del base en India
(~2 puntos) supera el margen de H5; PTQ con la configuración por defecto y sensibilidad a la calibración solo en India
y una semilla; QAT sin destilación y solo en GPU; D10 de India con 9 instancias de prueba; el bootstrap no captura la
variación entre entrenamientos ni la del calibrador; en India las exploratorias se formularon tras ver la prueba;
RDD2022 no incluye Latinoamérica (no hay datos públicos de vías peruanas); los motores de TensorRT y OpenVINO son
específicos de este hardware y software (en otro equipo solo el ONNX es portable); una sola familia de modelos y un
solo método de destilación.

**Trabajo futuro:** destilar durante la QAT; otros métodos de destilación y maestros con mayor ventaja; variar el
conjunto de calibración en todos los modelos; otros países de RDD2022 y datos de vías latinoamericanas, en particular
peruanas; seguimiento con ID para contar daños en video.

---

## 9. Entorno, instalación y ejecución

| Elemento | Valor |
|---|---|
| GPU / CPU / RAM | NVIDIA RTX 4060 8 GB · Intel i7-12700KF · 32 GB (24 GB asignados a WSL) |
| Sistema | WSL2 (Ubuntu 26.04) sobre Windows 11 |
| Python | 3.13, venv `~/.venvs/yolokd` (disco de Linux) |
| Librerías clave | PyTorch 2.14 (CUDA 13.0), ultralytics **8.4.164**, TensorRT **10.16**, OpenVINO 2026.4, NNCF 3.4, ModelOpt |
| Driver NVIDIA | 621.24 (CUDA 13.5) |

### Instalación (una sola vez, en WSL)

```bash
cd "/mnt/d/1-Personal/5-Studies/MaestriaIA/S2/Vision de computadora/proyecto_yolo/Codigo"
bash scripts/setup_wsl.sh            # instala uv, crea el venv con Python 3.13 e instala requirements.txt
source ~/.venvs/yolokd/bin/activate
python scripts/check_env.py          # verifica CUDA, TensorRT, OpenVINO y ultralytics → results/env_check.json
```

### Corridas largas

Se lanzan dentro de `tmux` para que sigan si se cierra la terminal:

```bash
tmux new -s nombre          # abrir sesión
bash scripts/....sh         # lanzar
# Ctrl+B y luego D          → dejarlo corriendo
tmux attach -t nombre       # volver a verlo
```

### Notebooks

| Notebook | Contenido | Tiempo aprox. |
|---|---|---|
| `notebooks/pruebas_modelos.ipynb` | Parte A (India) y Parte B (Japón): datos, huellas de los modelos, evaluación, ECE, análisis por clase, bootstrap e hipótesis; cada sección se compara con los resultados oficiales | 50–70 min con B = 1 000 |
| `notebooks/umbral_confianza.ipynb` | Umbral de confianza y NMS de operación de los 12 alumnos (validación → prueba) | depende de la GPU |
| `notebooks/resnet.ipynb` | Experimento aparte: YOLO con backbone ResNet-18 entrenado en India y Japón con el protocolo del estudio; mAP@0.5, mAP@0.5:0.95, P y R frente a los YOLO11 | 5–12 h por dataset (entrenamiento) |

- Se ejecutan desde la carpeta `notebooks/` con *Run All*.
- **En WSL** (`~/.venvs/yolokd`) se reevalúan todos los formatos.
- **En Windows** (`Codigo/venv`): sin TensorRT ni OpenVINO solo se reevalúan los `.pt`; el resto usa las predicciones
  oficiales de `runs/`. Si no existe la ruta de WSL, los datos se leen de la copia local `data/yolo/`.

---

## 10. Reproducibilidad, desviaciones y cómputo

- **Semillas:** Python, NumPy y PyTorch fijadas en cada corrida; `deterministic=True`.
- **Trazabilidad:** cada corrida guarda `args.yaml`, copia de los yaml usados (`usada_*.yaml`) y `entorno.json`
  (versiones, GPU y commit). Cada motor queda registrado con su hash SHA-256 en `results/tables/engines.csv`.
- **Prueba reservada:** el conjunto de prueba se miró por primera vez en la Fase 6 (India 2026-10-18, Japón
  2026-11-25).
- **Desviaciones del protocolo:** 16 registradas en `results/tables/protocol_deviations.csv`, con motivo y si fueron
  antes o después de ver la prueba.
- **Bitácora:** [results/LOG.md](results/LOG.md) registra fecha, comando, resultado y decisiones de cada fase.
- **Cómputo:** 114.5 h de GPU (`results/tables/compute_budget.csv`): India ~56 h (incluye el maestro YOLO11l, pruebas
  de tiempo y exploraciones) y Japón ~59 h.

---

## 11. Licencia

El código se distribuye bajo la **GNU Affero General Public License v3.0 (AGPL-3.0)** ([LICENSE](LICENSE)), la misma
de [Ultralytics](https://github.com/ultralytics/ultralytics), sobre la que se construye (por ejemplo, `src/train/cwd.py`
extiende su `DetectionTrainer`):

- Cualquiera puede usar, estudiar, modificar y ejecutar este código, también para reproducir los experimentos.
- Quien distribuya una versión modificada, o la ofrezca como servicio en red, debe publicar su código fuente bajo
  AGPL-3.0.

El repositorio **no incluye** las imágenes ni las anotaciones de RDD2022 (solo las listas de nombres de archivo en
`data/splits/`); el conjunto de datos se obtiene de su fuente original y está sujeto a su propia licencia.

## 12. Créditos y referencias

- **RDD2022.** D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal y Y. Sekimoto, "RDD2022: A multi-national image dataset
  for automatic road damage detection", *Geoscience Data Journal*, vol. 11, n.º 4, pp. 846–862, 2024,
  doi:10.1002/gdj3.260. <https://github.com/sekilab/RoadDamageDetector>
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
