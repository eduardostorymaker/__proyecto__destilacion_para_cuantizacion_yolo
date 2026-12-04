# Fundamentos experimentales

Documento de trabajo para entender y discutir el proceso completo y sus resultados, como base de la explicación
final. Se va ampliando a medida que se revisa cada etapa. Fuente de verdad: [CLAUDE.md](CLAUDE.md) (diseño D1–D9),
[results/LOG.md](results/LOG.md) (bitácora) y [README.md](README.md) (resultados y comandos).

Última actualización: 2026-11-26.

---

## 1. Pipeline completo del estudio

```
RDD2022 (XML)          ┌─► Maestro YOLO11m ──────────────┐ (congelado)
   │                   │                                 ▼
   ▼                   │                       Alumno KD YOLO11n × 3 semillas
1. Datos ──────────────┼─► Alumno base YOLO11n × 3 semillas        │
 (limpieza,            │            │                              │
  partición,           │            └──────────────┬───────────────┘
  calibración)         │                           ▼
                       │       5. PTQ: TensorRT FP32/FP16/INT8 · OpenVINO FP32/INT8
                       │       5b. ModelOpt: PTQ-MO (control) y QAT
                       │                           ▼
                       │       6. Evaluación en test (mAP, AP por clase, ECE)
                       │                           ▼
                       │       7. Bootstrap pareado + Holm (5 hipótesis)
                       │       8. Eficiencia (latencia, FPS, tamaño)
                       │       9. Tablas y figuras
                       └─ todo dos veces: India y Japón (réplica)
```

Por cada dataset: 7 modelos FP32 (1 maestro y 6 alumnos), 45 exportaciones cuantizadas y 52 evaluaciones en test.

---

## 2. Etapas

### Etapa 0. Entorno

- **Base:** WSL2 con Ubuntu, Python 3.13, PyTorch con CUDA, Ultralytics 8.4.164, TensorRT 10.16, OpenVINO, NNCF y
  ModelOpt.
- **Dos versiones fijadas a propósito:**
  - **TensorRT 10:** es la última rama con cuantización INT8 implícita por calibrador.
  - **Ultralytics 8.4.164:** su exportador define cómo se calibra.
- **Verificación:** `scripts/check_env.py` comprueba GPU, TensorRT y OpenVINO y guarda las versiones
  (`results/env_check.json`).

### Etapa 1. Datos (D1)

**Entrada:** el `train` oficial de RDD2022, en `data/raw/`, ya descargado. El test oficial no tiene etiquetas, así
que train, validación y test salen del `train` oficial.

1. **Conversión:** de anotaciones Pascal VOC (XML) a formato YOLO, con 4 clases: D00 grieta longitudinal, D10 grieta
   transversal, D20 piel de cocodrilo y D40 bache.
2. **Limpieza**, en este orden y contando cada paso:
   1. Se borran solo las cajas de otras clases (D01, D11, D43, D44, D50…).
   2. Las cajas fuera de la imagen se recortan a los bordes.
   3. Se borran las cajas de menos de 1 px.
   4. Se deja una sola copia de cada caja duplicada.
   5. Se eliminan las imágenes corruptas; no hubo ninguna.
   6. Las imágenes sin cajas se conservan como fondo.
3. **Auditoría:** imágenes en raw frente a las convertidas, cajas por etiqueta original, cajas eliminadas por regla y
   porcentaje de fondo (`results/tables/data_audit.csv`).
4. **Partición 70/15/15:** estratificación iterativa multietiqueta (Sechidis et al., 2011) sobre la presencia por
   imagen de las 4 clases más el fondo, con semilla 42.
   - **India:** 5 396 / 1 144 / 1 166 imágenes.
   - **Japón:** 7 346 / 1 595 / 1 565 imágenes.
5. **Conjunto de calibración INT8:** 500 imágenes **solo de train**, estratificadas igual y completadas con fondo
   hasta 500. Es el mismo conjunto para todos los modelos, para la PTQ y para la QAT.
6. **Estadísticas:** instancias por clase y split (`dataset_stats.csv`).

**Diferencias entre datasets:**

| | India | Japón |
|---|---|---|
| Imágenes | 7 706 | 10 506 |
| Fondo | 58 % | 25 % |
| Instancias de D10 en test | 9 | 591 |
| Tamaño de imagen | 720×720 | 600×600, 540×540 y 1024×1024 |

### Etapa 1b. Pruebas de tiempo, antes de gastar GPU

- **Qué se midió:** 3 épocas del maestro con AMP y sin AMP, y 3 del alumno. Se registró tiempo por época, VRAM y NaN.
- **Resultado:** FP32 satura los 8 GB y es ~7× más lento.
- **Decisión:** AMP (precisión mixta) para todos los modelos. AMP no es cuantización: los pesos maestros se guardan en
  FP32.

### Etapa 2. Maestro (D2)

- **Modelo:** YOLO11m desde pesos COCO.
- **Entrenamiento:** 300 épocas con paciencia 50, imgsz 640, batch 8, SGD con lr0 0.01, aumentación por defecto de
  Ultralytics, `deterministic=True` y caché en disco.
- **India, segundo candidato:** como el 11m apenas superaba a los alumnos, se entrenó también un YOLO11l. La regla,
  fijada antes de ver su resultado, era usarlo solo si superaba al 11m por al menos 0.010 de mAP@0.5:0.95 en
  validación. No lo hizo (0.144 frente a 0.147), así que el maestro es el **YOLO11m**.
- **Japón:** solo YOLO11m, decidido de antemano. Su mejor época fue la 81, con mAP@0.5 de 0.571 en validación.

### Etapa 3. Alumnos base

- **Modelo:** YOLO11n desde COCO, con los mismos hiperparámetros que el maestro.
- **Entrenamiento:** 300 épocas **sin parada temprana**, con semillas 0, 1 y 2.
- **Modelo final:** el best.pt elegido por el fitness de Ultralytics en validación.

### Etapa 4a. Implementación de CWD y prueba de humo (D3)

- **Implementación propia:** `src/train/cwd.py`, una subclase del entrenador de Ultralytics. La fórmula está adaptada
  de MMRazor. No se usa la KD integrada de Ultralytics.
- **Funcionamiento:**
  - El maestro, congelado, recibe el **mismo batch aumentado** que el alumno.
  - Se toman los mapas de características de las 3 entradas de la cabeza: P3, P4 y P5.
  - Convoluciones 1×1 (adaptadores) llevan los canales del alumno a los del maestro.
  - Por cada canal, el mapa se convierte en una distribución espacial con softmax (τ = 1) y se minimiza la
    divergencia KL entre la del alumno y la del maestro.
- **Pérdida total:** L = L_det + λ·L_CWD.
- **Qué se ajusta:** los pesos del backbone y del cuello del alumno, y los adaptadores. La cabeza de detección aprende
  solo de L_det; el maestro no cambia.
- **Verificación (`check_kd`):** L_CWD baja, el best.pt del alumno KD tiene exactamente los mismos tensores que el del
  base (los adaptadores no se guardan) y los ONNX tienen igual número de parámetros.

### Etapa 4b. Piloto de λ y alumnos KD

- **Piloto:** λ ∈ {0.5, 1.0, 2.0}, semilla 0 y 50 épocas; se elige por la mAP@0.5:0.95 de **validación**. Se repitió
  en Japón y en los dos datasets salió **λ = 1.0**, con λ·L_CWD en ~8 % de L_det.
- **Alumnos KD:** 3 semillas con el λ elegido, 300 épocas cada uno. `check_kd` pasó en todas las corridas.

### Etapa 5. PTQ (D4)

**Punto de partida:** el best.pt FP32 de cada modelo. Cada precisión se genera **por separado desde ese FP32**, sin
cadenas del tipo FP32 → FP16 → INT8.

**GPU (TensorRT), con el exportador de Ultralytics:** el modelo pasa de PyTorch a ONNX y de ONNX a un engine de
TensorRT.

| Precisión | Qué hace TensorRT |
|---|---|
| FP32 | Referencia de la GPU |
| FP16 | Media precisión |
| INT8 (PTQ implícita) | Pasa las 500 imágenes de calibración, toma el máximo absoluto de cada activación (MinMax) y elige por velocidad qué capas van en INT8 y cuáles quedan en FP16 |

En los engines INT8, la sigmoide de la cabeza queda en FP32 y la DFL en FP16. Al final, ~65–68 % de las capas de
cómputo quedan en INT8.

**CPU (OpenVINO):** FP32 e INT8 con NNCF. Se calibra con las mismas 500 imágenes y la cabeza queda excluida.

**Qué se cuantiza:** los 6 alumnos en todo, y el maestro solo en TensorRT, como referencia. Son 33 exportaciones por
dataset.

**Controles:**
- Las imágenes de calibración son de train, nunca de validación ni de prueba.
- Cada engine se construye **una sola vez** y se registra con su **SHA-256**, junto con las versiones de driver,
  CUDA, TensorRT y OpenVINO (`results/tables/engines.csv`).
- Se cuenta en qué precisión quedó cada capa (`engine_layers.csv`).

### Etapa 5b. PTQ-MO y QAT con ModelOpt (D5)

**Herramienta:** NVIDIA ModelOpt, con cuantización **explícita**: inserta nodos Q/DQ (cuantizar y descuantizar) en el
grafo.

1. **Calibración:** se insertan cuantizadores (pesos por canal, activaciones por tensor) y se calibran con el
   algoritmo "max" usando las 500 imágenes **sin aumentación**. Ultralytics usaría por defecto lotes aumentados; se
   cambió para cumplir el diseño.
2. **Control PTQ-MO:** ese modelo solo calibrado se exporta (ONNX con Q/DQ → TensorRT). Sirve para medir cuánto
   aporta el ajuste fino frente a cuánto aporta el esquema.
3. **QAT:** 30 épocas de ajuste fino con los cuantizadores activos. Usa lr0 0.001, sin warmup ni mosaico y **solo
   L_det**, también en los alumnos KD. El modelo final es el best.pt por validación.
4. **Exportación:** ONNX con Q/DQ → TensorRT INT8. TensorRT no recalibra porque las escalas ya vienen en el grafo;
   ~41 % del cómputo queda en INT8.

Son 12 exportaciones por dataset (6 PTQ-MO y 6 QAT). La configuración se congeló el 2026-10-18, después de una
prueba de humo evaluada solo en validación.

### Etapa 6. Evaluación en test (D6)

**Primer momento en que se mira el test de cada dataset:** India el 2026-10-18 y Japón el 2026-11-25.

- **Protocolo:** letterbox cuadrado 640×640, batch 1, conf 0.001 e iou 0.7. Es igual para los 52 modelos, incluido el
  .pt de PyTorch.
- **Control de consistencia:** el .pt FP32 debe coincidir con TensorRT FP32 (|Δ mAP@0.5| < 0.002). Se cumplió en los
  14 modelos FP32 de los dos datasets, con un máximo de 0.0008.
- **Métricas:**
  - mAP@0.5 y mAP@0.5:0.95;
  - AP por clase;
  - precisión y recall en el máximo F1;
  - mAP sin D10;
  - **ECE**: detecciones con confianza ≥ 0.25, emparejadas con IoU ≥ 0.5 y 15 intervalos.
- **Pérdida por cuantización:** ΔmAP siempre **dentro del mismo motor**: TensorRT FP32 − TensorRT cuantizado, y
  OpenVINO FP32 − OpenVINO INT8.
- **Salidas para el bootstrap:** se guardan las predicciones y los aciertos exactos por imagen.

### Etapa 7. Estadística (D7)

- **Bootstrap pareado:** 1 000 remuestreos de las imágenes de test con semilla 42 y **los mismos índices para todos
  los modelos**. En cada réplica se recalculan mAP y ECE de cada modelo.
- **Diferencia D:** se calcula por semilla (base_s frente a KD_s) y se promedia sobre las 3. D > 0 favorece a la KD.
- **Confirmatorias:** H3a, H3b, H4a, H4b y H5. Llevan valor p bootstrap centrado y corrección de Holm sobre las 5. H5
  es de no inferioridad con δ = 0.010 e IC 90 %.
- **Exploratorias:** H1, H2a, H2b, H4c, H4d y E01–E18, solo con IC 95 %.
- **Control:** sin remuestreo, la réplica reproduce la mAP de Ultralytics (|Δ| ≤ 0.000005).
- **Por dataset:** cada uno tiene su propia familia y su Holm. La coincidencia entre datasets se reporta de forma
  descriptiva.

| P | Pregunta | Hipótesis | Tipo |
|---|---|---|---|
| P1 | ¿La KD mejora al alumno en FP32? | H1 | exploratoria |
| P2 | ¿El alumno KD cuantizado supera al base cuantizado con el mismo método? | H2a (PTQ), H2b (QAT) | exploratorias |
| P3 | ¿La KD reduce la pérdida de mAP por cuantización? | H3a (PTQ), H3b (QAT) | confirmatorias |
| P4 | ¿El alumno KD cuantizado está mejor calibrado y su calibración se deteriora menos? | H4a, H4b (ECE); H4c, H4d (ΔECE) | confirmatorias / exploratorias |
| P5 | ¿Un alumno KD con PTQ alcanza a un alumno base con QAT? | H5 (no inferioridad, δ = 0.010) | confirmatoria |

### Etapa 8. Eficiencia (D8)

- **Medición:** batch 1, 3 repeticiones de 50 calentamientos y 500 medidas, con preproceso, inferencia y NMS por
  separado. FPS = 1000 / latencia media.
- **Controles:**
  - La huella de cada engine se verifica antes de medir.
  - El sistema debe estar sin carga.
  - El reloj de la GPU queda **fijado en 2505 MHz**, y cada repetición se valida. El driver bajaba el reloj con batch 1
    y duplicaba la latencia.
- **Japón:** solo como verificación. La latencia difiere de la de India menos de 6 %, así que el paper reporta la de
  India.

### Etapa 9. Tablas y figuras

`python -m src.report.paper_tables` genera las Tablas III, V, VI, VII y VIII con India y Japón, y la figura de mAP
por método de cuantización de cada dataset.

---

## 3. Análisis exploratorios, fuera del diseño principal

| Análisis | Dónde | Hallazgo |
|---|---|---|
| `ptq_check` | validación | La PTQ INT8 degrada a los alumnos (~3 puntos). Descubrió que `rect=True` infla la mAP del .pt en 1–2 puntos, de ahí el letterbox cuadrado para todos |
| Diagnóstico del maestro INT8 | validación | El colapso del maestro viene de activaciones extremas en su cabeza (máx/p99.99 hasta 37) que arruinan la escala MinMax |
| Sensibilidad a la calibración | test, después de la Fase 7 | Con otros 2 conjuntos de calibración, la pérdida de cada modelo varía hasta 0.007 y el ECE mucho más |

---

## 4. Salvaguardas metodológicas

- **Test reservado:** maestro, λ, configuración de la QAT y las exploraciones se eligieron con validación.
- **Reglas fijadas antes del resultado:** selección del maestro, elección de λ, configuración de la QAT, plan
  estadístico y decisiones de Japón.
- **Mismas condiciones para los dos alumnos:** mismos hiperparámetros, mismas semillas, mismas imágenes de calibración
  y mismo protocolo de evaluación. La única diferencia es L_CWD.
- **Trazabilidad:** cada desviación queda en `results/tables/protocol_deviations.csv` (13 en total). Cada corrida
  guarda su configuración y sus versiones, y cada engine su hash.

---

## 5. Resultados y hallazgos por etapa

*(Pendiente: se completa a medida que revisemos cada etapa.)*
