# Bitácora de experimentos

## 2026-09-27 — Fase 0: entorno y estructura

- Entorno elegido: WSL2 (Ubuntu 26.04, 24 GB RAM), Python 3.13 en venv `~/.venvs/yolokd` (uv).
  Se descartó Python 3.14 porque TensorRT 10 no tiene versión para él y TensorRT 11 cambia el
  método INT8 (Q/DQ con ModelOpt, capas mixtas en float).
- Versiones fijadas en `requirements.txt`: ultralytics 8.4.164, torch 2.14.0+cu130,
  TensorRT 10.16.1.11 (rama 10, PTQ con IInt8EntropyCalibrator2), OpenVINO 2026.4.0, NNCF 3.4.0.
- Dataset movido de `dataset/` a `data/raw/` (RDD2022/India ya descomprimido:
  train = 7 706 imágenes + 7 706 XML; test = 1 959 imágenes sin etiquetas).
- Incidencia: numpy 2.5.3 chocaba con nncf 3.4.0 (exige numpy<2.5) → numpy fijado en 2.4.6.
- `scripts/setup_wsl.sh` ejecutado; lock completo en `requirements.lock.txt`.
- `scripts/check_env.py`: todo OK → torch 2.14.0+cu130 (CUDA 13.0, RTX 4060 8 GB),
  TensorRT 10.16.1.11 (FP16 e INT8 disponibles), OpenVINO 2026.4.0 (CPU i7-12700KF),
  NNCF 3.4.0, ultralytics 8.4.164, onnx 1.23.0. RAM visible en WSL: 23.5 GB.
- **Resultado: Fase 0 completada.**

## 2026-09-27 — Fase 1: preparación de datos

- `python -m src.data.prepare_dataset` y `python -m src.data.dataset_stats` (config `configs/data_prep.yaml`).
- 7 706 imágenes (720×720). Instancias conservadas: D00 1 555 · D10 68 · D20 2 021 · D40 3 187.
- Eliminadas 1 372 instancias (`results/tables/removed_labels.csv`): D44 1 062, D01 179, D43 57,
  D11 45, D50 28, D0w0 1 (probable errata de D00; se eliminó según la regla).
- Fondo: 3 921 imágenes sin anotaciones + 562 que quedaron sin cajas tras el filtrado (58 % del total).
- Partición estratificada por clase más rara presente (D10 > D00 > D20 > D40 > fondo), semilla 42:
  train 5 394 / val 1 155 / test 1 157. Listas en `data/splits/`.
- Test: D00 227 · D10 14 (9 imágenes) · D20 303 · D40 427 instancias.
- Calibración INT8: 500 imágenes de train (semilla 42), `configs/calib.yaml`; verificado que 0 están fuera de train.
- Datos YOLO en el disco de Linux: `~/datasets/rdd2022_india_yolo` (lectura ~4 GB/s).
- **Alerta:** D10 tiene solo 68 instancias; su AP en test (14 instancias) sería muy ruidoso.
- **Decisión (2026-09-27): se excluye D10 del estudio** → clases D00, D20, D40. Datos regenerados:
  - Conservadas: D00 1 555 · D20 2 021 · D40 3 187. Eliminadas 1 440 (incluye D10 68).
  - Fondo: 3 921 originales + 577 por filtrado (15 imágenes que solo tenían D10 pasan a fondo).
  - Estratos: D00 > D20 > D40 > fondo. train 5 394 / val 1 156 / test 1 156.
  - Test: D00 227 · D20 301 · D40 453 instancias. Calibración: 500 imágenes de train (492 instancias).
- **Resultado: Fase 1 completada.**

## 2026-09-27 — Fase 2: maestro (preparación)

- `configs/train.yaml`: imgsz 640, 150 épocas, patience 0 (sin parada temprana), SGD lr0 0.01,
  momentum 0.937, wd 5e-4, cos_lr, close_mosaic 10, aumentación por defecto, deterministic, seed 0.
- Prueba de velocidad YOLO11m (RTX 4060, 10 % de train, 1 época):
  batch 16 → 7.8 GB (satura), 0.047–0.10 s/img · batch 8 → 4.1 GB, 0.023 s/img.
  Decisión: maestro con batch 8 (nbs=64 → acumulación de gradiente equivalente). Alumnos se mantienen en 16.
- Prueba de humo (`--humo`, 1 época, 5 % de train) OK; pesos COCO en `runs/pretrained/`.
- Pendiente: entrenamiento completo (`bash scripts/train_teacher.sh`, ~6 h estimadas).

## 2026-09-28 — Cambio de diseño (paper v3) y Fase 1 rehecha

- CLAUDE.md actualizado al diseño v3 (P1 ΔmAP, P2 ECE, P3 KD+PTQ vs base+QAT; D1–D8).
- Se revierte la exclusión de D10 → 4 clases: D00=0, D10=1, D20=2, D40=3.
- Reglas de limpieza D1 aplicadas en orden (`python -m src.data.prepare_dataset`):

| Etiqueta original | Cajas | R1 otra clase | R2 recortadas | R3 <1 px | R4 duplicadas | R5 img corrupta | Conservadas |
|---|---|---|---|---|---|---|---|
| D40 | 3 187 | 0 | 0 | 0 | 0 | 0 | 3 187 |
| D20 | 2 021 | 0 | 0 | 0 | 0 | 0 | 2 021 |
| D00 | 1 555 | 0 | 0 | 0 | 0 | 0 | 1 555 |
| D44 | 1 062 | 1 062 | – | – | – | – | 0 |
| D01 | 179 | 179 | – | – | – | – | 0 |
| D10 | 68 | 0 | 0 | 0 | 0 | 0 | 68 |
| D43 | 57 | 57 | – | – | – | – | 0 |
| D11 | 45 | 45 | – | – | – | – | 0 |
| D50 | 28 | 28 | – | – | – | – | 0 |
| D0w0 | 1 | 1 | – | – | – | – | 0 |
| **Total** | **8 203** | **1 372** | **0** | **0** | **0** | **0** | **6 831** |

- a) Imágenes: raw 7 706 = data/yolo 7 706 (0 corruptas; 0 con tamaño XML ≠ tamaño real).
- c) Fondo: 4 483 imágenes (58.18 %) = 3 921 sin objetos en el XML + 562 cuyas únicas cajas eran de otras clases.
- d) "Filas" eliminadas en la versión anterior: eran **cajas** (líneas de etiqueta), no imágenes.
  v1 (4 clases, 2026-09-27): 1 372 cajas de clases fuera del estudio (D44, D01, D43, D11, D50, D0w0),
  las mismas que hoy elimina la regla 1. v2 (3 clases): 1 440 = esas 1 372 + las 68 de D10.
  Ninguna imagen se eliminó en ninguna versión; las imágenes que quedaron sin cajas pasaron a fondo
  (562 en v1, 577 en v2).
- Partición: estratificación iterativa multietiqueta (iterative-stratification 0.1.9; 4 clases + fondo),
  semilla 42 → train 5 396 / val 1 144 / test 1 166 imágenes.
- Test: D00 227 · D10 **9** (9 imágenes) · D20 300 · D40 464 instancias. **Aviso: D10 < 10 en test.**
- Calibración: 500 imágenes de train estratificadas (iterstrat devolvió 503; se quitaron 3 de fondo
  al azar con semilla 42). Imágenes con D00 72 · D10 4 · D20 114 · D40 99. Verificado: 0 fuera de train.

## 2026-09-28 — Decisiones tras la auditoría (Fase 1 aprobada)

- Datos aprobados. Clases eliminadas por la regla 1 y su justificación: D01/D11 (juntas de
  construcción), D43/D44 (desgaste de pasos peatonales y de líneas) y D50 (tapas de alcantarilla)
  no son clases de la tarea estándar RDD (Maeda et al., 2018). "D0w0" (1 caja) se considera una
  etiqueta ambigua y se elimina sin corregirla a mano. El 58.2 % de fondo se conserva sin submuestrear.
- D10: se mantiene la partición con semilla 42 (9 instancias en test). mAP de 4 clases = métrica
  principal; mAP sin D10 = análisis de sensibilidad.
- Calibrador INT8 (D4): exportador de Ultralytics 8.4.164 tal cual → MinMax, sigmoide de la cabeza
  en FP32, convoluciones de salida y DFL en FP16. Se reportará `results/tables/engine_layers.csv`.
- Caché de entrenamiento: `cache='disk'` para todas las corridas (D2).
- D7 reemplazada por el plan estadístico preespecificado (H1a, H1b, H2a, H2b, H3; Holm; δ = 0.010).

## 2026-09-28 — Fase 1b: pruebas de tiempo

- `bash scripts/fase1b_tiempos.sh` (config `configs/timing.yaml`), batch 8, imgsz 640, cache disk.
- Maestro YOLO11m, AMP vs FP32 (tiempo por época de entrenamiento; validación ~12 s aparte):

| Maestro YOLO11m | Época 1 | Épocas 2–3 | VRAM máx. | NaN |
|---|---|---|---|---|
| amp=True | 114 s | 111–112 s (+11–12 s val) | 4.2 GB | no |
| amp=False (FP32) | 947 s | ~810 s (1.2 s/lote, época 2 al 79 %) | 8.07 GB (satura 8 GB) | no |

  FP32 llena la VRAM de la RTX 4060 y desborda a memoria compartida del sistema: ~7× más lento.
  La prueba FP32 se detuvo en la época 2 (79 %) por decisión del usuario; los datos salen del log.
- **Decisión (usuario, 2026-09-28): amp=True para todos los modelos (maestro, alumnos y QAT).**
- Alumno YOLO11n (amp=True): 32.5 s/época (28.5 train + 4.0 val), VRAM 1.47 GB, sin NaN.
- Maestro YOLO11m (amp=True), promedio épocas 2–3: 123.4 s/época (111.8 train + 11.6 val), VRAM 4.21 GB, sin NaN.
- Pérdidas (results.csv) finitas y decrecientes en ambos casos; mAP50 de val tras 3 épocas: maestro 0.062, alumno 0.067.
- Forward del maestro (eval, autocast, batch 8): 52.7 ms/lote × 675 lotes = +36 s por época KD
  (sin la CWD ni los adaptadores) → época KD estimada ≈ 69 s.
- Estimación total (AMP; `results/tables/timing.csv`):

| Bloque | Épocas | Horas |
|---|---|---|
| Maestro (cota superior, patience=50) | 1 × 300 | 10.3 |
| Alumnos base | 3 × 300 | 8.1 |
| Alumnos KD | 3 × 300 | 17.0 |
| Piloto λ | 3 × 50 | 2.8 |
| QAT (factor 1.5 supuesto) | 6 × 30 | 2.4 |
| **Total** | | **40.7 h (~1.7 días de GPU)** |

- **Resultado: Fase 1b completada.**

## 2026-09-29 — Fase 2: maestro listo para lanzar

- Corrida previa `runs/teacher/teacher_s0` (diseño v2: 3 clases, 150 épocas, cos_lr; detenida en la
  época 47) movida a `runs/obsoletos/teacher_s0_v2_3clases_150ep`. No se usa en el diseño v3.
- Prueba de humo (`bash scripts/train_teacher.sh --humo`) con la config D2 OK: 4 clases, amp, batch 8,
  nbs 64, patience 50, cache disk, SGD, cos_lr=False, seed 0.
- Pendiente: entrenamiento completo (`bash scripts/train_teacher.sh`, ≤ ~10 h).

## 2026-09-30 — Fase 2: maestro entrenado

- `runs/teacher/teacher_s0` (log `runs/logs/teacher_20260929_231734.log`). 198 épocas en 6.2 h.
- EarlyStopping (patience=50): **best.pt = época 148** (fitness máx.), **last.pt = época 198**.
- Métricas de VALIDACIÓN (no test) de best.pt, validación final de Ultralytics:

| Clase | Inst. val | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| **Todas** | 1 026 | 0.362 | 0.389 | **0.344** | **0.148** |
| D00 | 231 | 0.356 | 0.346 | 0.309 | 0.135 |
| D10 | 9 | 0.104 | 0.111 | 0.035 | 0.013 |
| D20 | 304 | 0.538 | 0.622 | 0.597 | 0.270 |
| D40 | 482 | 0.451 | 0.477 | 0.435 | 0.174 |

- last.pt (época 198): mAP@0.5 0.346, mAP@0.5:0.95 0.143. Máx. mAP@0.5 de la corrida: 0.351 (época 159).
- Revalidación de best.pt en val (batch 8, conf 0.001, iou 0.7; el 0.344 de arriba usa batch 16 de
  la validación final del entrenamiento, diferencia por el relleno de imágenes):
  AP@0.5 D00 0.3114 · D10 0.0342 · D20 0.5971 · D40 0.4372 → mAP@0.5 (4 clases) 0.3450, mAP@0.5:0.95 0.1471.
  **Sin D10 (3 clases): mAP@0.5 = 0.4486, mAP@0.5:0.95 = 0.1921.**
- Convergencia (`results/figures/teacher_convergence.png`): fitness máx. en la época 148 (0.1676);
  máx. mAP@0.5:0.95 también en la 148 (0.1479); máx. mAP@0.5 en la 159 (0.3510).
  Regresión lineal de la mAP de val por época:

| Tramo | Métrica | Cambio por 50 épocas | IC 95 % | p |
|---|---|---|---|---|
| 149–198 (tras best) | mAP@0.5 | −0.0026 | [−0.0053, +0.0002] | 0.075 |
| 149–198 (tras best) | mAP@0.5:0.95 | −0.0019 | [−0.0025, −0.0013] | <0.001 |
| 99–148 (antes de best) | mAP@0.5 | +0.0279 | [+0.0238, +0.0319] | <0.001 |
| 99–148 (antes de best) | mAP@0.5:0.95 | +0.0127 | [+0.0113, +0.0141] | <0.001 |

  Conclusión: el maestro convergió; en las últimas 50 épocas la mAP@0.5 está plana y la
  mAP@0.5:0.95 baja levemente, así que la parada temprana no cortó un aprendizaje en curso.
- Observaciones: la mAP se estabiliza desde ~época 120; la pérdida de caja en val sube desde
  ~época 90 (1.93 → 2.09) mientras la de train sigue bajando → sobreajuste en localización, que la
  parada temprana corta. La precisión global oscila (0.3–0.6) por D10 (9 instancias en val).
- **Resultado: Fase 2 completada.** Maestro para KD: `runs/teacher/teacher_s0/weights/best.pt`.

## 2026-09-30 — Fase 4a: implementación CWD y prueba de humo

- Implementación propia (`src/train/cwd.py`) como subclase de `DetectionTrainer`. Fórmula CWD adaptada de
  MMRazor (`open-mmlab/mmrazor`, `mmrazor/models/losses/cwd.py`, commit 0919f692878fe0037ff94bc90e46eed721c64a39).
  Ultralytics 8.4.164 trae `DistillationModel` propio, pero usa L2 ponderada por confianza con proyector MLP
  (no CWD), así que no se usa.
- Detalles: características = entradas de Detect (P3, P4, P5) tomadas de `preds["feats"]` (sin hooks);
  maestro `runs/teacher/teacher_s0/weights/best.pt` congelado, eval(), no_grad, autocast, mismo batch aumentado;
  adaptadores conv 1×1 64/128/256 → 256/512/512 canales (214 272 parámetros) fuera del modelo (grupo propio del
  optimizador SGD con las mismas lr/momentum/weight decay; recorte de gradiente norma 10 como el modelo;
  inicializados con `fork_rng` para no alterar la secuencia aleatoria respecto del alumno base).
  L = L_det + λ·L_CWD·batch (L_det de Ultralytics ya viene × batch); τ = 1.0; L_CWD sumada en los 3 niveles.
  `results.csv` registra `train/cwd` (L_CWD sin λ) por época.
- Prueba de humo (`--kd on --seed 0 --humo`: λ = 1.0, 2 épocas, fraction 0.05) + verificación
  `python -m src.train.check_kd`:
  - L_CWD 1.4837 → 1.4432 (baja); L_det (box+cls+dfl) 16.61 → 14.84. Con λ = 1, L_CWD ≈ 9 % de L_det.
  - best.pt KD y base: 499 tensores con claves y formas idénticas; sin adaptadores ni maestro.
  - ONNX KD y base: 2 624 974 parámetros ambos.
- **Resultado: Fase 4a completada.** Listo para Fase 3 (`--kd off --seed N`) y piloto de λ (`--kd on --piloto λ`).

## 2026-10-01 — Fase 3: alumnos base (seeds 0, 1, 2)

- `for s in 0 1 2; do bash scripts/train_student.sh --kd off --seed $s; done` → `runs/students/student_base_s{0,1,2}`.
- 300 épocas cada uno (sin parada temprana), ~2.7 h por corrida, sin NaN.

| Corrida | best (época) | val mAP@0.5 / 0.5:0.95 en best | last (300) mAP@0.5 / 0.5:0.95 | Pendiente últ. 50 ép. (mAP@0.5 / 0.5:0.95, por 50 ép.) |
|---|---|---|---|---|
| base_s0 | 202 | 0.3670 / 0.1514 | 0.3415 / 0.1384 | −0.0023 / −0.0027 |
| base_s1 | 238 | 0.3332 / 0.1417 | 0.3321 / 0.1364 | −0.0006 / −0.0029 |
| base_s2 | 114 | 0.3244 / 0.1403 | 0.3294 / 0.1363 | −0.0021 / −0.0000 |

- Todos convergieron (mAP plana o bajando levemente en las últimas 50 épocas).
- Revalidación en val de best.pt (batch 8, conf 0.001, iou 0.7), comparada con el maestro:

| Modelo | mAP@0.5 | mAP@0.5:0.95 | D00 | D10 | D20 | D40 | mAP@0.5 sin D10 |
|---|---|---|---|---|---|---|---|
| Maestro YOLO11m | 0.3450 | 0.1471 | 0.3114 | 0.0342 | 0.5971 | 0.4372 | 0.4486 |
| base_s0 | 0.3657 | 0.1510 | 0.3439 | 0.1492 | 0.5684 | 0.4012 | 0.4378 |
| base_s1 | 0.3339 | 0.1417 | 0.3264 | 0.0342 | 0.5764 | 0.3985 | 0.4338 |
| base_s2 | 0.3248 | 0.1408 | 0.2491 | 0.0972 | 0.5619 | 0.3910 | 0.4007 |
| Alumnos base (media ± d.e.) | 0.3415 ± 0.0215 | 0.1445 ± 0.0057 | | | | 0.3969 ± 0.0053 | 0.4241 ± 0.0203 |

- **Alerta:** el maestro apenas supera a los alumnos. En mAP@0.5 global (4 clases) base_s0 lo supera, por el AP
  de D10 (9 instancias en val: 0.149 vs 0.034). Sin D10 el maestro gana por ~2.5 puntos (0.449 vs 0.424) y en
  D40 por ~4 puntos (0.437 vs 0.397); en mAP@0.5:0.95 la diferencia es de ~0.3 puntos. Pendiente de decisión
  del usuario antes del piloto de λ (Fase 4b).
- **Resultado: Fase 3 completada** (corridas válidas; la alerta afecta a la Fase 4b, no a estas corridas).

## 2026-10-01 — Exploración: maestro YOLO11l (sin cambio de diseño)

- Motivo: el maestro YOLO11m apenas supera a los alumnos base (ver Fase 3).
- `scripts/exploracion/explora_teacher_l.py`: YOLO11l (COCO) con la config D2 (amp, batch 8, cache disk),
  3 épocas completas; salida en `runs/exploracion/teacher_l_3ep`, log `runs/logs/explora_teacher_l.log`.

| | YOLO11m (Fase 1b) | YOLO11l (exploración) |
|---|---|---|
| Parámetros / GFLOPs | 20.0 M / 67.8 | 25.3 M / 86.8 |
| s/época train + val (sin la 1.ª) | 111.8 + 11.6 = 123 s | 129.8 + 13.0 = 143 s |
| VRAM máx. (batch 8, AMP) | 4.2 GB | 5.3 GB |
| NaN en 3 épocas | no | no |
| Forward maestro (eval, autocast, batch 8) | 52.7 ms → +36 s/época KD | 66.3 ms → +45 s/época KD |
| Canales de entrada de Detect | 256/512/512 | 256/512/512 (mismos adaptadores) |

- Costo estimado de cambiar a YOLO11l: maestro ≤ 11.9 h (300 ép.; ~8 h si para como el 11m en ~200),
  KD +2.3 h (3 × 300) y piloto +0.4 h → ~11–15 h de GPU adicionales.
- Pendiente de decisión del usuario.

## 2026-10-01 — Fase 2b: segundo maestro YOLO11l (preparación)

- Decisión del usuario: entrenar también YOLO11l como maestro y conservar el YOLO11m (`runs/teacher/teacher_s0`).
- `configs/train.yaml`: nuevo bloque `maestro_l` (yolo11l.pt, seed 0, patience 50, `teacher_l_s0`), misma config D2.
  `src/train/train_teacher.py --rol maestro_l`.
- Regla de selección fijada ANTES del resultado (`configs/kd.yaml`, seleccion_maestro): revalidar best.pt de
  ambos en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7); YOLO11l solo si su mAP@0.5:0.95 ≥ la del
  YOLO11m (0.1471) + 0.010; si no, YOLO11m.
- Prueba de humo `bash scripts/train_teacher.sh --rol maestro_l --humo` OK (args: yolo11l, batch 8, amp,
  patience 50, cache disk).
- Pendiente: entrenamiento completo (~8–12 h).

## 2026-10-02 — Fase 2b: maestro YOLO11l entrenado y selección de maestro

- `bash scripts/train_teacher.sh --rol maestro_l` → `runs/teacher/teacher_l_s0`. 155 épocas en 6.1 h, sin NaN.
  EarlyStopping (patience 50): best.pt = época 105, last.pt = época 155.

| | YOLO11m (teacher_s0) | YOLO11l (teacher_l_s0) |
|---|---|---|
| Épocas / horas | 198 / 6.2 h | 155 / 6.1 h |
| Época best / last | 148 / 198 | 105 / 155 |
| Máx. mAP@0.5 en la corrida | 0.3510 (ép. 159) | 0.3428 (ép. 133) |

- Revalidación de best.pt en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7):

| Maestro | mAP@0.5 | **mAP@0.5:0.95** | D00 | D10 | D20 | D40 | mAP@0.5 sin D10 | mAP@0.5:0.95 sin D10 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11m | 0.3450 | **0.1471** | 0.3114 | 0.0342 | 0.5971 | 0.4372 | 0.4486 | 0.1921 | 0.363 | 0.389 |
| YOLO11l | 0.3389 | **0.1444** | 0.2839 | 0.0731 | 0.5727 | 0.4261 | 0.4276 | 0.1814 | 0.437 | 0.342 |

- **Regla de selección (fijada el 2026-10-01): YOLO11l necesitaba mAP@0.5:0.95 ≥ 0.1571; obtuvo 0.1444
  (−0.0027 frente al 11m). → Se usa YOLO11m** (`configs/kd.yaml` sin cambios de ruta). Ambos se conservan.
- Curvas (`results/figures/teachers_m_vs_l.png`): ambos maestros siguen trayectorias casi idénticas época a
  época hasta ~120 (misma semilla y orden de datos); el 11l tiene un pico en la época 105 y luego se mantiene
  en ~0.14 de mAP@0.5:0.95, por debajo del 11m. Regresión épocas 106–155 del 11l: +0.0024 por 50 ép.
  (IC 95 % ±0.0019), arrastrada por la caída inmediatamente posterior al pico; aun extrapolada a 300 épocas
  quedaría lejos del umbral (0.1571).
- Conclusión: más capacidad (+26 % de parámetros) no mejora al maestro en RDD2022-India; refuerza que el
  techo lo pone el conjunto de datos, no el tamaño del modelo. Se documenta en Limitaciones.
- **Resultado: Fase 2b completada.**

## 2026-10-03 — Exploración: ¿la PTQ degrada a los alumnos base? (en VALIDACIÓN, no test)

- `PYTHONPATH=. python scripts/exploracion/ptq_check.py` (config `configs/exploracion_ptq.yaml`); tabla
  `results/tables/exploracion_ptq_val.csv`; engines en `runs/exploracion/ptq_check/` (corridas originales intactas).
  Exportación según D4 (TensorRT 10.16, imgsz 640, batch 1, estático, simplify; INT8 con el exportador de
  Ultralytics y `configs/calib.yaml`). Evaluación en val, batch 1, conf 0.001, iou 0.7.
- Se usó validación a propósito: el split test queda reservado para la evaluación final (D6/D7).

| Alumno | Variante | mAP@0.5 | mAP@0.5:0.95 | AP@0.5 D40 | mAP@0.5 sin D10 | P | R | MB |
|---|---|---|---|---|---|---|---|---|
| base_s0 | PyTorch FP32 (rect) | 0.3659 | 0.1511 | 0.4011 | 0.4381 | 0.491 | 0.353 | 5.3 |
| base_s0 | PyTorch FP32 (cuadrado) | 0.3449 | 0.1414 | 0.3880 | 0.4218 | 0.381 | 0.389 | 5.3 |
| base_s0 | TensorRT FP32 | 0.3449 | 0.1415 | 0.3879 | 0.4218 | 0.382 | 0.388 | 12.8 |
| base_s0 | TensorRT FP16 | 0.3604 | 0.1439 | 0.3931 | 0.4232 | 0.383 | 0.391 | 7.4 |
| base_s0 | TensorRT INT8 | 0.3061 | 0.1221 | 0.3533 | 0.3755 | 0.419 | 0.349 | 4.5 |
| base_s1 | PyTorch FP32 (rect) | 0.3337 | 0.1416 | 0.3981 | 0.4336 | 0.410 | 0.356 | 5.3 |
| base_s1 | PyTorch FP32 (cuadrado) | 0.3231 | 0.1315 | 0.4009 | 0.4226 | 0.399 | 0.347 | 5.3 |
| base_s1 | TensorRT FP32 | 0.3232 | 0.1315 | 0.4008 | 0.4227 | 0.399 | 0.347 | 12.9 |
| base_s1 | TensorRT FP16 | 0.3230 | 0.1315 | 0.4023 | 0.4225 | 0.393 | 0.350 | 7.4 |
| base_s1 | TensorRT INT8 | 0.2928 | 0.1125 | 0.3532 | 0.3696 | 0.411 | 0.318 | 4.5 |
| base_s2 | PyTorch FP32 (rect) | 0.3248 | 0.1407 | 0.3911 | 0.4007 | 0.359 | 0.396 | 5.3 |
| base_s2 | PyTorch FP32 (cuadrado) | 0.3031 | 0.1263 | 0.3984 | 0.3793 | 0.296 | 0.357 | 5.3 |
| base_s2 | TensorRT FP32 | 0.3032 | 0.1264 | 0.3987 | 0.3794 | 0.281 | 0.350 | 12.9 |
| base_s2 | TensorRT FP16 | 0.3028 | 0.1261 | 0.3979 | 0.3790 | 0.297 | 0.358 | 7.6 |
| base_s2 | TensorRT INT8 | 0.2795 | 0.1163 | 0.3509 | 0.3448 | 0.534 | 0.301 | 4.5 |

- Pérdida respecto de TensorRT FP32 (Δ = FP32 − cuantizado; media ± d.e. de 3 semillas):

| Métrica | FP16 | INT8 | INT8 relativo |
|---|---|---|---|
| mAP@0.5 | −0.0050 ± 0.0091 | **+0.0310 ± 0.0076** | −9.5 % |
| mAP@0.5:0.95 | −0.0007 ± 0.0015 | **+0.0162 ± 0.0052** | −12.1 % |
| AP@0.5 D40 | −0.0020 ± 0.0030 | **+0.0433 ± 0.0076** | −10.9 % |
| mAP@0.5 sin D10 | −0.0003 ± 0.0010 | **+0.0447 ± 0.0094** | −10.9 % |
| Recall | −0.0040 ± 0.0029 | +0.0394 ± 0.0099 | −10.9 % |

- **Conclusión: la PTQ INT8 degrada a los 3 alumnos base de forma consistente (3/3 semillas, todas las
  métricas): ~3 puntos de mAP@0.5 (−9.5 %) y ~4.3 puntos en D40.** FP16 no pierde precisión (|Δ| ≤ 0.002 sin
  D10; el +1.5 de FP16 en base_s0 viene de D10, 9 instancias). El fundamento de P1 se confirma.
- INT8 sube la precisión y baja el recall (base_s2: P 0.28 → 0.53): la cuantización desplaza las confianzas,
  lo que apunta a efectos en la calibración (P2, ECE).
- **Hallazgo metodológico:** PyTorch FP32 con la validación por defecto de Ultralytics (rect=True, letterbox
  rectangular) da 1–2 puntos más de mAP@0.5 que con letterbox cuadrado; PyTorch con rect=False reproduce
  TensorRT FP32 (|Δ| ≤ 0.0001). Un engine estático de 640×640 siempre usa letterbox cuadrado. Para que ΔmAP
  mida solo la cuantización, la referencia FP32 debe evaluarse con el mismo preprocesado (rect=False o el
  engine TensorRT FP32). Pendiente de decisión del usuario para D6.

## 2026-10-15 — Fase 4b (parte 1): piloto de λ preparado

- `scripts/pilot_lambda.sh`: entrena `pilot_kd_l{λ}_s0` para λ ∈ {0.5, 1.0, 2.0} (seed 0, 50 épocas, config D2,
  maestro YOLO11m) en `runs/pilot/` y luego corre `python -m src.train.select_lambda`.
- Regla fijada antes de ver resultados (`configs/kd.yaml`, piloto): se elige el λ con mayor mAP@0.5:0.95 de
  best.pt revalidado en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7). `select_lambda` también reporta
  por λ: L_CWD de la época 1 a la última, si baja, el peso de λ·L_CWD sobre L_det y NaN. No modifica kd.yaml.
- Prueba de humo del flujo completo (`--piloto λ --humo`, 2 épocas, 5 % de train, + `select_lambda --humo`) OK.
  L_CWD baja con los 3 λ (≈1.48 → 1.43–1.45); peso de λ·L_CWD sobre L_det: 5 % (λ=0.5), 10 % (λ=1), 20 % (λ=2).
- Pendiente: piloto completo (~3 h).

## 2026-10-16 — Fase 4b (parte 1): piloto de λ completado

- `bash scripts/pilot_lambda.sh` → `runs/pilot/pilot_kd_l{0.5,1.0,2.0}_s0` (50 épocas, ~63 min cada uno;
  terminó 02:57). Un reinicio del PC a las 03:58 no afectó las corridas. Selección:
  `runs/logs/pilot_lambda_seleccion_20261016_025713.log`, `results/tables/pilot_lambda.csv`,
  `results/figures/pilot_lambda.png`.

| λ | L_CWD época 1 → 50 | ¿Baja? | λ·L_CWD / L_det (final) | NaN | val mAP@0.5 | **val mAP@0.5:0.95** | AP@0.5 D40 | mAP@0.5 sin D10 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 1.456 → 0.467 | sí | 4.3 % | no | 0.3121 | 0.1341 | 0.3248 | 0.3726 |
| **1.0** | 1.421 → 0.409 | sí | 7.6 % | no | **0.3279** | **0.1437** | **0.3747** | 0.3969 |
| 2.0 | 1.366 → 0.363 | sí | 13.8 % | no | 0.3027 | 0.1302 | 0.3744 | 0.3991 |

- L_CWD baja con los 3 λ (−68 % a −73 %); el pequeño salto en la época 41 coincide con el cierre del mosaico
  (close_mosaic=10), esperado. Escala razonable: λ·L_CWD = 4–14 % de L_det.
- Según la regla fijada (mayor mAP@0.5:0.95 de validación): **λ = 1.0** (0.1437; +0.010 sobre λ=0.5,
  +0.014 sobre λ=2.0). λ=1.0 es el valor central de la rejilla (no está en un extremo).
- Advertencia: una sola semilla y 50 épocas; la mAP seguía subiendo en la época 50 para los 3 λ.
- Pendiente: confirmación del usuario para fijar `lambda: 1.0` en `configs/kd.yaml`.

## 2026-10-16 — Fase 4b (parte 2): λ fijado y alumnos KD listos

- **Decisión del usuario: λ = 1.0** (`configs/kd.yaml`), según la regla del piloto.
- Nuevo `--reanudar` en `src/train/train_student.py` (retoma desde `weights/last.pt`). Para el alumno KD, los
  adaptadores se guardan en `weights/kd_adaptadores_last.pt` en cada checkpoint (no entran en best.pt/last.pt)
  y se restauran al reanudar. Prueba: humo KD de 2 épocas, proceso matado tras la época 1 y reanudado → retoma en
  la época 2, adaptadores restaurados, termina OK. Una corrida reanudada no es idéntica bit a bit a una sin cortes
  (estado aleatorio del cargador de datos): si se usa en una corrida final, se anota aquí.
- Pendiente: `for s in 0 1 2; do bash scripts/train_student.sh --kd on --seed $s; done` (~17 h).

## 2026-10-17 — Repositorio preparado para publicación (GitHub público)

- `.gitignore` ampliado (pesos, exportaciones, cachés `.npy`, `.zip`, `.env`, editores) y `paper/` excluida
  (borrador no publicado).
- Historial reescrito con `git filter-branch` para eliminar `paper/` de todos los commits (copia de seguridad
  previa del `.git` fuera del repositorio). Verificado: 0 commits con `paper/`, 0 objetos `.docx`.
- Los identificadores de commit cambiaron. Los `entorno.json` de `runs/` guardan los antiguos; equivalencias:

| Commit antiguo | Commit nuevo | Mensaje |
|---|---|---|
| 6a788e7 | 8467def | Fase 0: estructura del proyecto, requirements y verificación de entorno |
| c218c81 | 4537746 | Fase 0 completada: entorno WSL2 + Python 3.13 verificado, lock de dependencias |
| b5c294c | b98dbf8 | Fase 1: preparación de datos RDD2022-India (YOLO, partición estratificada, calibración) |
| ed4f531 | b74a81e | Fase 1: excluir D10 (68 instancias) y regenerar datos con 3 clases |
| f7a0af0 | 2e4a9ef | Fase 2: script de entrenamiento del maestro YOLO11m y configs/train.yaml |
| 62de3a8 | 334f2cf | Diseño v3 en CLAUDE.md y Fase 1 rehecha: 4 clases, reglas D1, auditoría, estratificación iterativa |
| 126aec7 | c041af4 | Diseño: calibrador de Ultralytics, cache disk, D7 preespecificada; Fase 1 aprobada |
| 42b1813 | 4d8fc25 | Fase 1b: pruebas de tiempo (AMP vs FP32, alumno, forward del maestro) y estimación total |
| 8032b58 | 7ea415c | Fase 2: maestro listo (humo con config D2), corrida v2 archivada |
| 464b6ed | 2c9902b | Fase 2 (resultados) y Fase 4a: CWD propia, script de alumnos, verificación de humo |
| 4da7577 | 9d26c23 | LOG: mAP exacta sin D10 y análisis de convergencia del maestro |
| f4a1a78 | ab950e0 | Fase 3: alumnos base s0-s2 entrenados; alerta maestro vs alumnos |
| cd99f24 | c4a8f9d | Exploración: maestro YOLO11l (3 épocas, tiempos, VRAM, costo KD) |
| 9af54ed | e288c9d | Fase 2b: segundo maestro YOLO11l (config, --rol, regla de selección, humo OK) |
| f872c72 | 22dac85 | Fase 2b: YOLO11l entrenado; regla de selección → se usa YOLO11m |
| b8a0c4e | 809e374 | Exploración PTQ en val: INT8 degrada ~3 pts mAP50 (3/3 semillas); rect vs cuadrado |
| 1fd858d | 85380f7 | Fase 4b: piloto de λ (script, regla de selección, select_lambda) y humo del flujo |
| 52d1514 | 924e15a | Fase 4b: piloto de λ completado (propuesta λ=1.0) |
| 0162042 | d3bddc6 | Fase 4b: λ=1.0 en kd.yaml; --reanudar con restauración de adaptadores |
| eab2e7c | 9922569 | README: guía del proyecto, fases, scripts y resultados |
| 30d0e57 | f018aa4 | gitignore: pesos, exportaciones, cachés .npy, zip, .env y editores |
| 35ac428 | 747b716 | Excluir paper/ del repositorio (borrador no publicado) |

## 2026-10-17 — Fase 4b (parte 2): alumnos KD entrenados (λ = 1.0)

- `for s in 0 1 2; do bash scripts/train_student.sh --kd on --seed $s; done` → `runs/students/student_kd_s{0,1,2}`.
  300 épocas cada uno, 6.2–6.4 h por corrida (estimado: 5.7 h), sin NaN, **sin reanudaciones** (`resume: false`).
- best.pt: épocas 157 (s0), 274 (s1), 113 (s2). mAP de val plana o bajando levemente en las últimas 50 épocas.
- L_CWD: 1.42 → 0.41 (época 50) → 0.38 (época 300) en las 3 semillas; al final λ·L_CWD ≈ 11.4 % de L_det.
  En las últimas 100 épocas L_CWD sube levemente (+0.015 por 100 épocas), en parte por el cierre del mosaico
  en la época 291 (mismo salto visto en el piloto).
- `python -m src.train.check_kd` para cada semilla (KD vs. base de la misma semilla): **TODO OK** en las 3.
  best.pt KD con 499 tensores idénticos al base (sin adaptadores ni maestro); ONNX de 2 624 974 parámetros en ambos.
- Revalidación en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7):

| Modelo | mAP@0.5 | mAP@0.5:0.95 | D00 | D10 | D20 | D40 | mAP@0.5 sin D10 | mAP@0.5:0.95 sin D10 |
|---|---|---|---|---|---|---|---|---|
| Maestro YOLO11m | 0.3450 | 0.1471 | 0.3114 | 0.0342 | 0.5971 | 0.4372 | 0.4486 | 0.1921 |
| kd_s0 | 0.3378 | 0.1478 | 0.3012 | 0.0671 | 0.5863 | 0.3966 | 0.4280 | 0.1859 |
| kd_s1 | 0.3493 | 0.1458 | 0.3378 | 0.0445 | 0.5868 | 0.4282 | 0.4509 | 0.1857 |
| kd_s2 | 0.3529 | 0.1465 | 0.3096 | 0.1142 | 0.5802 | 0.4077 | 0.4325 | 0.1851 |

| Métrica (val, media ± d.e.) | Alumnos base | Alumnos KD | KD − base | KD − base por semilla (s0, s1, s2) |
|---|---|---|---|---|
| mAP@0.5 | 0.3415 ± 0.0215 | 0.3467 ± 0.0079 | +0.0052 | −0.028, +0.015, +0.028 |
| mAP@0.5:0.95 | 0.1445 ± 0.0056 | 0.1467 ± 0.0010 | +0.0022 | −0.003, +0.004, +0.006 |
| AP@0.5 D40 | 0.3969 ± 0.0053 | 0.4108 ± 0.0160 | +0.0139 | −0.005, +0.030, +0.017 |
| mAP@0.5 sin D10 | 0.4241 ± 0.0204 | 0.4371 ± 0.0121 | +0.0130 | −0.010, +0.017, +0.032 |
| mAP@0.5:0.95 sin D10 | 0.1805 ± 0.0081 | 0.1856 ± 0.0004 | +0.0051 | −0.001, +0.002, +0.014 |

- Lectura (descriptiva, en val; no es un contraste del paper): la KD mejora levemente al alumno en FP32 (2/3
  semillas; s0 empeora en mAP@0.5 por D10) y, sobre todo, **reduce la variabilidad entre semillas** (d.e. de
  mAP@0.5:0.95 0.0010 vs 0.0056). Los alumnos KD alcanzan al maestro en mAP@0.5:0.95 (0.1467 vs 0.1471).
- **Resultado: Fase 4b completada.**

## 2026-10-17 — Decisión D6 (preprocesado) y complementos de la exploración PTQ

- **Confirmación: la exploración PTQ (2026-10-03) usó solo VALIDACIÓN, nunca test.** Evidencia:
  `configs/exploracion_ptq.yaml` (`split: val`); en `runs/logs/exploracion_ptq_check*.log` hay 11 lecturas de
  `labels/val` (evaluaciones), 6 de `labels/train` (cargadores de calibración INT8 sobre `calib.txt`, imágenes
  de train) y 0 menciones de `test`.
- Precisión y recall de esa exploración (punto de máximo F1 de Ultralytics; Δ = FP32 − cuantizado, TensorRT):

| Alumno | P FP32 | P FP16 | P INT8 | R FP32 | R FP16 | R INT8 |
|---|---|---|---|---|---|---|
| base_s0 | 0.382 | 0.383 | 0.419 | 0.388 | 0.391 | 0.349 |
| base_s1 | 0.399 | 0.393 | 0.411 | 0.347 | 0.350 | 0.318 |
| base_s2 | 0.281 | 0.297 | 0.534 | 0.350 | 0.358 | 0.301 |

| Δ (FP32 − cuantizado), media ± d.e. | FP16 | INT8 |
|---|---|---|
| Precisión | −0.004 ± 0.011 | −0.101 ± 0.133 (sube en 3/3 semillas) |
| Recall | −0.004 ± 0.003 | +0.039 ± 0.010 (baja en 3/3 semillas, −10.9 %) |

  INT8 vuelve al modelo más conservador (más precisión, menos recall). La precisión es inestable porque es un
  solo punto de operación (umbral de máximo F1 promediado sobre clases, sensible a D10).
- **Decisión del usuario (D6):** todos los modelos, incluido el .pt FP32, se evalúan con letterbox cuadrado
  640×640 (`rect=False`) y batch 1. ΔmAP dentro del mismo motor: GPU = TRT FP32 − TRT {FP16, INT8, QAT INT8};
  CPU = OV FP32 − OV INT8. El .pt FP32 (rect=False) es control de consistencia frente a TRT FP32
  (|Δ mAP@0.5| < 0.002; en la exploración fue ≤ 0.0001). ECE y bootstrap usan esas mismas predicciones.

## 2026-10-17 — Fase 5: PTQ implementada; primer modelo exportado

- `src/quant/export_all.py` (config `configs/quant.yaml`, lanzador `scripts/export_all.sh`): para cada modelo,
  TensorRT FP32/FP16/INT8 y OpenVINO FP32/INT8 (maestro: solo TensorRT; incluye FP32 porque ΔmAP se calcula
  dentro del mismo motor, D6). Cada precisión se exporta por separado desde best.pt; imgsz 640, batch 1,
  estático, simplify. Salida `runs/exports/{modelo}_{formato}_{precision}/`; tabla `results/tables/exports.csv`.
- Verificación de calibración: antes de exportar se comprueba que `calib.yaml` (train y val) apunta a las 500
  imágenes de `data/splits/calib.txt`, contenidas en train y sin intersección con val/test; en cada INT8 se
  guarda el mensaje de Ultralytics "collecting INT8 calibration images from 'data=.../configs/calib.yaml'"
  (columna `calibracion` de exports.csv) y la exportación falla si no aparece.
- Inspector de engines (`src/quant/engine_layers.py`): precisión de cada capa según el tipo de dato de su
  salida → `results/tables/engine_layers.csv`.
- Prueba con `student_base_s0` (`bash scripts/export_all.sh --modelos student_base_s0`), todo OK:

| Exportación | Tamaño | Tiempo |
|---|---|---|
| TensorRT FP32 | 12.8 MB | 86 s |
| TensorRT FP16 | 7.6 MB | 219 s |
| TensorRT INT8 | 4.5 MB | 353 s |
| OpenVINO FP32 | 10.2 MB | 2 s |
| OpenVINO INT8 | 3.2 MB | 28 s |

- Engine INT8 de student_base_s0: 198 capas (122 de cómputo, sin contar Reformat). Capas de cómputo:
  **68.0 % INT8, 15.6 % FP16, 16.4 % FP32**. Convoluciones (88): pesos INT8 en 79, FP16 en 8, FP32 en 1.
  Quedan en FP32, entre otras, el bloque de atención C2PSA (`model.10/.../attn`), algunas convoluciones de
  C3k2 (`model.8`, `model.22`) y la sigmoide final de la cabeza (`model.23`, forzada por Ultralytics).
  El INT8 de TensorRT es mixto, como se esperaba (D4).
- Pendiente: exportar los 6 modelos restantes (~75 min estimados).

## 2026-10-18 — Fase 5: PTQ completada (33 exportaciones)

- `bash scripts/export_all.sh` (log `runs/logs/export_all_20261018_160322.log`); saltó student_base_s0 (ya
  exportado) y terminó con `FIN` sin errores. `results/tables/exports.csv`: 33 filas, sin duplicados
  (6 alumnos × 5 + maestro × 3). Las 13 exportaciones INT8 (7 TensorRT + 6 OpenVINO) registran la
  calibración con `configs/calib.yaml`; verificación previa: 500 imágenes de train, ninguna de val/test.
- Tamaños (MB): alumnos TRT FP32 12.8–12.9, FP16 7.3–7.6, INT8 4.4–4.6; OV FP32 10.2, OV INT8 3.2.
  Maestro TRT FP32 90.2, FP16 41.5, INT8 21.9. Tiempo de exportación: ~11.5 min por alumno, ~13 min el maestro.
- Capas de los engines INT8 (`results/tables/engine_layers.csv`; capas de cómputo, sin Reformat):

| Modelo | Capas de cómputo | INT8 | FP16 | FP32 | Convoluciones con pesos INT8/FP16/FP32 |
|---|---|---|---|---|---|
| student_base_s0 | 122 | 68.0 % | 15.6 % | 16.4 % | 79/8/1 de 88 |
| student_base_s1 | 122 | 64.8 % | 22.1 % | 13.1 % | 79/8/1 de 88 |
| student_base_s2 | 122 | 64.8 % | 17.2 % | 18.0 % | 79/8/1 de 88 |
| student_kd_s0 | 122 | 64.8 % | 15.6 % | 19.7 % | 79/8/1 de 88 |
| student_kd_s1 | 122 | 64.8 % | 22.1 % | 13.1 % | 79/8/1 de 88 |
| student_kd_s2 | 122 | 64.8 % | 18.0 % | 17.2 % | 79/8/1 de 88 |
| teacher_s0 | 147 | 71.4 % | 16.3 % | 12.2 % | 104/9/0 de 113 |

- Todos los alumnos quedan con el mismo patrón en las convoluciones (79 INT8, 8 FP16 y 1 FP32) y ~65–68 % de
  capas de cómputo en INT8. El reparto entre FP16 y FP32 de las capas no INT8 varía entre engines (TensorRT
  elige la táctica más rápida por capa al construir), sin diferencia sistemática entre base y KD (INT8:
  base 65.9 % ± 1.8, KD 64.8 % ± 0.0). La comparación base vs. KD no queda sesgada por la composición del engine.
- **Resultado: Fase 5 completada.**

## 2026-10-18 — Fase 6: evaluación en TEST (PTQ; la QAT se evaluará después)

- Decisión del usuario: evaluar primero los modelos PTQ (opción a) y dejar la QAT para después.
- `bash scripts/evaluate.sh` → `src/eval/evaluate.py` (config `configs/eval.yaml`): 40 evaluaciones en test
  (7 .pt FP32 + 33 exportaciones), letterbox cuadrado 640×640 (rect=False), batch 1, conf 0.001, iou 0.7,
  save_json. TensorRT y .pt en GPU; OpenVINO en CPU. Predicciones en `runs/eval/*/predictions.json`.
  Tablas: `results/metrics.csv`, `results/tables/consistency_pt_vs_trt.csv`, `results/tables/delta_map.csv`.
- ECE (`src/eval/ece.py`): conf ≥ 0.25, emparejamiento greedy por confianza con IoU ≥ 0.5, correcta si
  coincide la clase, 15 intervalos de igual ancho sobre [0, 1]. Probado con casos sintéticos antes de usarlo.
- Ground truth de test: 1 166 imágenes, 1 000 cajas.
- **Control de consistencia (.pt FP32 vs TRT FP32): OK en los 7 modelos** (|Δ mAP@0.5| ≤ 0.00083 < 0.002).

Resultados (TensorRT, media ± d.e. de 3 semillas; descriptivo, la inferencia es la Fase 7):

| | FP32 mAP@0.5 | INT8 mAP@0.5 | Δ mAP@0.5 INT8 | Δ mAP@0.5:0.95 INT8 | Δ AP@0.5 D40 INT8 | ECE FP32 | ECE INT8 |
|---|---|---|---|---|---|---|---|
| Base | 0.3103 ± 0.0197 | 0.2752 ± 0.0121 | 0.0351 ± 0.0091 | 0.0148 ± 0.0048 | 0.0556 ± 0.0197 | 0.0883 | 0.0964 |
| KD | 0.3163 ± 0.0049 | 0.2849 ± 0.0039 | 0.0314 ± 0.0068 | 0.0132 ± 0.0046 | 0.0469 ± 0.0077 | 0.0975 | 0.1128 |
| Maestro | 0.3292 | 0.1509 | 0.1783 | 0.0859 | 0.1141 | 0.0967 | nan |

- Por semilla, Δ mAP@0.5 INT8 (base vs KD): s0 0.0387 vs 0.0243, s1 0.0418 vs 0.0378, s2 0.0248 vs 0.0322 →
  D = base − KD: +0.0144, +0.0040, −0.0074 (2/3 a favor de KD; media +0.0037).
- ECE INT8 (base vs KD): s0 0.0879 vs 0.0810, s1 0.0454 vs 0.0696, s2 0.1560 vs 0.1877 → D = base − KD:
  +0.0069, −0.0242, −0.0317 (1/3 a favor de KD). El ECE varía mucho por semilla (s2 alto en ambos grupos).
- FP16 (TensorRT) no pierde precisión (|Δ| ≤ 0.003). OpenVINO INT8 (NNCF) casi no pierde: Δ mAP@0.5 base
  0.0032 ± 0.0076, KD −0.0014 ± 0.0029.
- **Alerta — maestro TensorRT INT8:** sus confianzas colapsan (máxima en test 0.197 frente a 0.851 en FP32;
  mediana del máximo por imagen 0.004 frente a 0.113). No hay detecciones con conf ≥ 0.25 → ECE = nan;
  mAP@0.5 0.329 → 0.151. Los alumnos INT8 conservan confianzas normales (máx. 0.91). Es un fallo de la
  calibración MinMax del exportador en el YOLO11m, no de la evaluación. Afecta solo al análisis exploratorio
  "ΔmAP del maestro frente a los alumnos". Pendiente de decisión del usuario.
- Observación menor: la precisión en el punto de máximo F1 de OpenVINO INT8 sube a ~0.60–0.65 con la mAP
  casi igual; es un punto de operación inestable (ver nota de la exploración PTQ).

## 2026-10-18 — Exploración: colapso de confianzas del maestro en TensorRT INT8 (en VALIDACIÓN)

- Decisión del usuario: investigar la causa antes de reportarlo (opción b). Sin cambios de diseño.
- `PYTHONPATH=. python scripts/exploracion/teacher_int8_diag.py` (log `runs/logs/exploracion_teacher_int8.log`,
  tabla `results/tables/exploracion_teacher_int8.csv`). Todo en validación.

| Variante (val) | mAP@0.5 | mAP@0.5:0.95 | Conf. máxima | Detecciones con conf ≥ 0.25 |
|---|---|---|---|---|
| Maestro TRT FP32 | 0.331 | 0.134 | 0.906 | 840 |
| **Maestro TRT INT8** | **0.145** | **0.053** | **0.254** | **2** |
| Maestro OV FP32 | 0.331 | 0.134 | 0.906 | 840 |
| Maestro OV INT8 (NNCF) | 0.330 | 0.134 | 0.910 | 866 |
| Alumno base_s0 TRT INT8 | 0.309 | 0.126 | 0.879 | 620 |

1. **El colapso es propio de TensorRT (calibración MinMax), no del modelo:** el mismo maestro cuantizado con
   OpenVINO/NNCF no pierde nada (0.331 → 0.330). También ocurre en validación, no solo en test.
2. **La cabeza queda cuantizada igual en maestro y alumno:** 43 capas; en la rama de clasificación (cv3), las 4
   convoluciones intermedias de cada nivel en INT8 y la convolución de salida en FP16, en ambos modelos.
3. **Causa: valores extremos en las activaciones de la cabeza del maestro.** Con 100 imágenes de calibración,
   cociente máximo absoluto / percentil 99.99 por convolución:
   - Maestro: mediana 2.4, pero en la cabeza hasta **37** (`model.23.cv3.2.1.1`: máx 474 frente a p99.99 de 12.8)
     y 14–36 en la rama de cajas (cv2).
   - Alumno base_s0: ninguna capa supera **2.4**; en la rama de clasificación, máx 69 con cociente 2.4.
   MinMax fija la escala INT8 con el máximo absoluto (474/127 ≈ 3.7 por nivel), así que los valores típicos
   (~13) quedan representados con unos 3–4 niveles: los logits de clase se destruyen y las confianzas caen.
- Conclusión para el paper: con la misma receta PTQ (TensorRT + MinMax), el modelo grande colapsa por valores
  extremos en su cabeza mientras los alumnos no; OpenVINO/NNCF es robusto a ese efecto. Se reporta el maestro
  INT8 de TensorRT tal cual, con esta explicación.

## 2026-10-18 — Fase 6 cerrada

- Por decisión del usuario, la Fase 6 se da por terminada con los modelos PTQ. Los modelos QAT (Fase 5b)
  se evaluarán con el mismo `src/eval/evaluate.py` y la misma configuración (`configs/eval.yaml`).

## 2026-10-18 — Fase 5b: QAT implementada y probada (humo)

- Ultralytics 8.4.164 trae QAT con ModelOpt (`train(quantize=8)`: `prepare_qat`, cuantización explícita Q/DQ).
  `src/quant/qat.py` (config `configs/qat.yaml`, lanzador `scripts/qat.sh`) la usa con dos cambios para cumplir D5:
  1. La calibración inicial usa las 500 imágenes de `configs/calib.yaml`, sin aumentación y con letterbox cuadrado
     (Ultralytics usa 8 lotes aumentados del cargador de entrenamiento). Misma config de ModelOpt y mismas capas
     en float que Ultralytics (salidas de la cabeza y DFL).
  2. Antes del ajuste fino se guarda y exporta el modelo solo calibrado ("ModelOpt PTQ", control).
- **Calibrador de ModelOpt por defecto (D5):** `mtq.INT8_DEFAULT_CFG`, algoritmo **"max"** (máximo absoluto);
  activaciones INT8 por tensor (axis=None) y pesos INT8 por canal de salida (axis=0). 428 cuantizadores en el YOLO11n.
- Ajuste fino: solo pérdida de detección (también para los alumnos KD), 30 épocas, lr0 0.001, lrf 0.01, warmup 0,
  mosaic 0, patience 30, AMP; resto igual a `configs/train.yaml`. Se exporta best.pt → ONNX con Q/DQ → TensorRT INT8
  (sin recalibrar). Filas nuevas en `exports.csv`: `tensorrt/mopt_int8` (control) y `tensorrt/qat_int8`.
- Instalados `nvidia-modelopt==0.47.0` y `huggingface_hub==2.2.0` (fijados en requirements.txt y en el lock).
- Prueba de humo (`--alumnos student_base_s0 --humo`: 1 época, 5 % de train), flujo completo OK. Validación
  (letterbox cuadrado, batch 1), student_base_s0:

| Variante | val mAP@0.5 | val mAP@0.5:0.95 |
|---|---|---|
| TensorRT FP32 | 0.3447 | 0.1414 |
| TensorRT PTQ INT8 (Ultralytics, Fase 5) | 0.3087 | 0.1258 |
| TensorRT ModelOpt PTQ INT8 (control, humo) | 0.3150 | 0.1327 |
| TensorRT QAT INT8 (1 época, 5 % de train, humo) | 0.3433 | 0.1371 |

- Velocidad: paso de entrenamiento con QAT 0.16 s/lote frente a 0.046 sin QAT (~3.5×); el modo determinista apenas
  influye (0.14 s sin él). ModelOpt no puede usar su extensión CUDA compilada (falta `nvcc` en WSL) y usa su versión
  en PyTorch. Estimación: 150–210 s por época → 1.3–1.8 h por alumno → **~9–11 h** para los 6 alumnos.
- `src/eval/evaluate.py`: ΔmAP de TensorRT ahora incluye `mopt_int8` y `qat_int8`.
- Pendiente: `bash scripts/qat.sh` (6 alumnos).

## 2026-10-18 — Controles antes de la Fase 5b (petición del usuario)

- **QAT congelada** (`configs/qat.yaml`): configuración final de D5 y punto de control = **best.pt por el fitness
  de Ultralytics en validación** (misma regla que los alumnos base y KD, D2); alternativa no elegida: última época.
  `src/quant/qat.py` lee `punto_control`. La prueba de humo de la QAT se evaluó solo en validación; el test de la
  QAT no se mira hasta evaluarla con `src/eval/evaluate.py`.
- **Desviaciones del protocolo:** `results/tables/protocol_deviations.csv` con 10 filas: reversión de D10, AMP,
  maestro YOLO11l candidato, letterbox rect=False / ΔmAP por motor, Japón diferido, calibrador de Ultralytics,
  cache='disk', maestro también en TRT FP32, orden PTQ-en-test antes de la QAT y calibración/punto de control de la
  QAT. Todas antes de ver test, salvo las dos últimas (después de ver el test de PTQ, antes del de QAT).
  **La fila "Japón diferido" queda PENDIENTE de completar por el usuario** (no hay registro en este LOG).
- **Engines con hash:** `src/quant/engines_registry.py` → `results/tables/engines.csv`: los 33 engines de la Fase 5
  registrados con SHA-256 y verificados (sin cambios desde su construcción en la Fase 5, antes de la Fase 6).
  Entorno: **driver NVIDIA 616.92, CUDA 13.4 (driver) / 13.0 (PyTorch), TensorRT 10.16.1.11, OpenVINO 2026.4.0**.
  `export_all.py` y `qat.py` registran cada engine nuevo; `evaluate.py` verifica el hash antes de evaluar.
- **Presupuesto de cómputo:** `python -m src.report.compute_budget` → `results/tables/compute_budget.csv`.
  Hasta hoy ~48 h de GPU (maestros 13.9 h incl. 1.6 h de la corrida v2 obsoleta, alumnos base 8.2 h, piloto λ 3.1 h,
  alumnos KD 18.9 h, exportación 1.4 h, resto pruebas/exploración/evaluación, parte estimada). QAT pendiente.
- **Exploratorio planificado (después de la Fase 6):** sensibilidad a la calibración: recalibrar base_s0 y kd_s0
  con 2 conjuntos de calibración adicionales (semillas 43 y 44, mismas reglas) y reportar la variación del ΔmAP.
- **Fase 8 (D8):** sistema sin otra carga, 3 repeticiones de la medición, registro del estado de los relojes de la
  GPU y uso exclusivo de los engines registrados (hash verificado).

## 2026-10-18 — Réplica en Japón (D9): decisión y Fase J1 (datos)

- Decisión del usuario: repetir el estudio completo con RDD2022-Japón como segundo dataset, con el mismo
  procedimiento que India (antes "Japón diferido"; fila actualizada en `results/tables/protocol_deviations.csv`).
  Documentado en CLAUDE.md (D9, pipeline J1–J9) y en el README.
- `data/raw/RDD2022/Japan.zip` descomprimido en `data/raw/RDD2022/Japan/` (train: 10 506 imágenes + 10 506 XML;
  test oficial: 2 627 imágenes sin etiquetas).
- `python -m src.data.prepare_dataset --config configs/japan/data_prep.yaml` (mismas reglas que India; solo cambian
  las rutas) y `dataset_stats`. Logs: `runs/logs/japan_prepare.log`, `runs/logs/japan_stats.log`.
- Auditoría (`results/japan/tables/data_audit.csv`):
  - Cajas originales 24 754: D20 6 199, D00 4 049, D44 3 995, D10 3 979, D50 3 553, D40 2 243, D43 736.
  - Regla 1 (otras clases): 8 284 eliminadas (D44, D50, D43). Regla 3 (< 1 px): 1 caja de D20. Reglas 2, 4 y 5: 0.
  - Conservadas 16 469: D00 4 049, D10 3 979, D20 6 198, D40 2 243.
  - Imágenes: 10 506 en raw = 10 506 en YOLO; 0 corruptas. Fondo: 2 606 (24.8 %) = 794 sin objetos + 1 812 cuyas
    únicas cajas eran de otras clases.
- Partición (estratificación iterativa, semilla 42): train 7 346 / val 1 595 / test 1 565.
  Test: D00 605, D10 591, D20 925, D40 361 instancias (D10 suficiente; en India eran 9).
- Calibración: 500 imágenes de train (iterstrat dio 492; se agregaron 8 de fondo con semilla 42). Verificado:
  contenidas en train, 0 en val/test, sin solapes entre splits.
- Tamaños de imagen variables (muestra: 600×600, 540×540, 1024×1024); India era 720×720. Se lleva todo a 640 con
  letterbox (mencionar en Métodos).
- YOLO en `~/datasets/rdd2022_japan_yolo` (865 MB).
- Pendiente: confirmar las decisiones propuestas en D9 (solo maestro 11m, repetir el piloto de λ, estadística por
  dataset con Holm propio) y generalizar los scripts de las fases 2–8 para aceptar la configuración de Japón.

## 2026-10-18 — D9 confirmada

- El usuario confirma las tres propuestas de D9, antes de cualquier resultado de Japón: maestro solo YOLO11m;
  repetir el piloto de λ en Japón; estadística D7 completa por separado en cada dataset (Holm propio por dataset),
  coincidencia entre datasets de forma descriptiva.
- La QAT de India aún no se ha lanzado.

## 2026-10-18 — Scripts generalizados para la réplica en Japón

- `src/utils/dataset.py`: argumento `--dataset {india,japan}` (por defecto india) en train_teacher, train_student,
  select_lambda, export_all, qat y evaluate; `scripts/pilot_lambda.sh` acepta `japan` como primer argumento.
  India usa `configs/*.yaml`; Japón, `configs/japan/*.yaml` (mismos nombres y opciones; solo cambian las rutas a
  `runs/japan/`, `results/japan/`, `data/splits/japan/`). `configs/japan/train.yaml` sin maestro YOLO11l;
  `configs/japan/kd.yaml` con λ = null hasta su piloto.
- Rutas que estaban fijas en el código pasan a la configuración: `splits_dir` (quant.yaml, qat.yaml) y
  `salida_exportaciones` (qat.yaml); en India conservan los valores anteriores.
- Pruebas: India sin cambios (export_all salta todo, consistencia idéntica, QAT verifica calibración); Japón: humo del
  maestro y del alumno base OK (`runs/japan/smoke/`, data = configs/japan/data.yaml); calibración de la QAT de Japón
  verificada contra `data/splits/japan`. La prueba de humo del alumno KD de Japón se hará tras J2 (necesita su maestro).

## 2026-10-19 — Fase 5b: QAT completada y evaluada en test

- `bash scripts/qat.sh` (log `runs/logs/qat_20261018_201933.log`), terminó con `FIN`. 6 controles "ModelOpt PTQ" +
  6 ajustes QAT (30 épocas, ~1.07 h cada uno; estimado 1.5–2 h) → 12 engines registrados con SHA-256 en
  `results/tables/engines.csv` y filas `mopt_int8` / `qat_int8` en `results/tables/exports.csv`. Sin NaN.
- Punto de control (regla congelada: best.pt por validación): épocas 1 (base_s0), 25 (base_s1), 1 (base_s2),
  4 (kd_s0), 20 (kd_s1), 30 (kd_s2). En base_s0 y base_s2 la mAP de val baja después de la época 1
  (base_s0: 0.360 → 0.343 en la época 30): el ajuste largo con lr0 0.001 y sin mosaico no mejora a todos.
- `bash scripts/evaluate.sh` (12 evaluaciones nuevas en test, misma configuración que la Fase 6; hashes verificados).
  Consistencia .pt vs TRT FP32 sin cambios (OK en los 7 modelos).

Resultados en test, TensorRT (Δ = FP32 − cuantizado; media ± d.e. de 3 semillas; descriptivo, inferencia en Fase 7):

| | Δ mAP@0.5 PTQ INT8 (Ultralytics) | Δ mAP@0.5 ModelOpt PTQ (control) | Δ mAP@0.5 QAT INT8 | Δ AP@0.5 D40 QAT | ECE QAT INT8 |
|---|---|---|---|---|---|
| Base | 0.0351 ± 0.0091 | 0.0062 ± 0.0092 | 0.0064 ± 0.0032 | 0.0070 ± 0.0015 | 0.0770 |
| KD | 0.0314 ± 0.0068 | 0.0129 ± 0.0031 | 0.0112 ± 0.0090 | 0.0199 ± 0.0019 | 0.0850 |

- mAP@0.5 QAT INT8 en test: base 0.3223 / 0.3058 / 0.2833 (media 0.3038); KD 0.3078 / 0.3003 / 0.3071 (media 0.3051).
- Por semilla, D = Δ_base − Δ_KD (QAT, mAP@0.5): −0.0014, −0.0115, −0.0014 (0/3 a favor de KD).
- H3 (vista previa): mAP@0.5(KD + PTQ INT8) − mAP@0.5(base + QAT INT8) por semilla: −0.0332, −0.0217, −0.0019
  (media −0.019, por debajo de −δ = −0.010).
- **Hallazgo:** casi toda la ganancia viene del esquema de cuantización de ModelOpt (Q/DQ explícito; ver la
  corrección del 2026-11-01 sobre el mecanismo), no del ajuste fino: el control "ModelOpt PTQ" ya pierde solo 0.006–0.013, frente a 0.031–0.035 de la PTQ implícita
  de TensorRT vía Ultralytics; la QAT apenas cambia eso. La QAT sí reduce el ECE respecto de FP32 (−0.011 a −0.013).
- Presupuesto de cómputo actualizado (`results/tables/compute_budget.csv`).
- **Resultado: Fase 5b completada.**

## 2026-10-19 — Fase 7: implementación y verificación de reproducción (detenida por D7)

- `src/eval/bootstrap.py` (config `configs/stats.yaml`; Japón: `configs/japan/stats.yaml`). Bootstrap pareado según D7:
  B = 1000, semilla 42, mismos índices de imagen para todos los modelos; en cada réplica cada imagen aporta sus
  detecciones y cajas reales tantas veces como salió sorteada, y la AP se calcula con `ap_per_class` de Ultralytics
  (AP interpolada en 101 puntos); emparejamiento por imagen con la misma lógica que `match_predictions`.
  Contrastes H1a–H3, p bootstrap centrado, Holm, IC por percentiles, signos por semilla y 18 exploratorios.
- Desviación registrada en `protocol_deviations.csv`: la Fase 7 se implementó después de ver los resultados
  descriptivos de test (sin cambiar nada de D7).
- **Verificación de reproducción (D7: |Δ| < 0.001) → FALLA con las predicciones de predictions.json:** 5 de 52 modelos
  fuera de tolerancia (peor: student_kd_s1 TRT INT8, Δ mAP@0.5 = +0.0030; mediana |Δ| = 0.00004). El análisis se
  detuvo sin calcular contrastes.
- **Causa confirmada:** predictions.json redondea cajas (3 decimales) y confianzas (5 decimales). Reevaluando
  student_kd_s1 TRT INT8 y capturando los aciertos exactos de Ultralytics por imagen, `ap_per_class` da 0.284062,
  idéntico a Ultralytics; con el json redondeado, 15 de 1 166 imágenes tienen algún acierto distinto.
- **Arreglo preparado (técnico, sin cambiar el diseño):** `src/eval/evaluate.py` guarda en cada evaluación
  `stats_por_imagen.npz` con los aciertos exactos de Ultralytics, y `--solo-stats` reevalúa los modelos ya
  evaluados solo para generarlos (comprobando que la mAP coincide con metrics.csv). `bootstrap.py` usa esos
  aciertos si existen; el ECE sigue usando predictions.json (diferencia por redondeo ≤ 4·10⁻⁶).
- Pendiente: confirmación del usuario para reevaluar (`bash scripts/evaluate.sh --solo-stats`) y correr el bootstrap.

## 2026-10-20 — Fe de erratas: criterio de best.pt (fitness de Ultralytics 8.4.164)

- En Ultralytics 8.4.164 el fitness que decide best.pt y la parada temprana es **solo mAP@0.5:0.95**
  (`DetMetrics.fitness`, pesos [P, R, mAP@0.5, mAP@0.5:0.95] = [0, 0, 0, 1]), no 0.1·mAP@0.5 + 0.9·mAP@0.5:0.95 como
  se usó en los análisis de este LOG. Los **modelos usados son correctos** (best.pt lo elige Ultralytics) y las
  revalidaciones de best.pt siguen valiendo; solo cambian algunas "épocas de best" reportadas:
  - student_base_s0 (India): best.pt = época **198** (se reportó 202). En esa época, val mAP@0.5 0.3649 /
    mAP@0.5:0.95 0.1515 (se reportó 0.3670 / 0.1514).
  - qat_kd_s2 (India): best.pt = época **5** (se reportó 30).
  - Las demás corridas de India coinciden (maestros 148 y 105; base_s1 238, base_s2 114; KD 157, 274, 113; piloto 47,
    49, 49; QAT 1, 25, 1, 4, 20).
- Corregidos el comentario de `configs/qat.yaml` (y `configs/japan/qat.yaml`) y la tabla de la Fase 3 del README.

## 2026-10-20 — J2: maestro YOLO11m de Japón

- `bash scripts/train_teacher.sh --dataset japan` (log `runs/logs/teacher_20261019_220716_dataset_japan.log`) →
  `runs/japan/teacher/teacher_s0`. 131 épocas en 5.6 h, sin NaN. EarlyStopping (patience 50): **best.pt = época 81**,
  last.pt = época 131.
- Validación (best.pt revalidado: imgsz 640, batch 8, conf 0.001, iou 0.7):

| Clase | AP@0.5 | AP@0.5:0.95 |
|---|---|---|
| **Todas** | **0.5711** | **0.2765** |
| D00 | 0.5515 | 0.2568 |
| D10 | 0.4418 | 0.1779 |
| D20 | 0.7077 | 0.3843 |
| D40 | 0.5833 | 0.2869 |

  P 0.579, R 0.548. Máx. mAP@0.5 de la corrida: 0.5826 (época 120).
- Convergencia (regresión de la mAP de val): épocas 32–81, +0.052 de mAP@0.5:0.95 por 50 épocas (aún aprendiendo);
  épocas 82–131, −0.003 ± 0.001 (plana/bajando) con mAP@0.5 +0.005 ± 0.002. Convergió en la métrica de selección.
- Comparado con India (maestro val mAP@0.5 0.345), Japón es un conjunto mucho más "aprendible" (más datos, menos
  fondo, D10 abundante).
- **Resultado: J2 completada.** Siguiente: J3 (alumnos base de Japón).

## 2026-10-20 — Fase 7: estadística de India (D7) completada

- `python -m src.eval.evaluate --solo-stats` (log `runs/logs/evaluate_solo_stats_india.log`): 52 reevaluaciones
  guardando los aciertos exactos de Ultralytics (`stats_por_imagen.npz`); **52/52 con mAP idéntica a metrics.csv**.
- `python -m src.eval.bootstrap` (log `runs/logs/bootstrap_india.log`, 745 s): **reproducción de Ultralytics OK**
  (máx. |Δ| = 0.000005). Réplicas con alguna clase ausente: 0 de 1000. Distribuciones en `results/bootstrap/*.npy`
  (réplica 0 = muestra original). Tablas: `results/tables/hypothesis_tests.csv`, `exploratory.csv`,
  `descriptive.csv`, `bootstrap_reproduccion.csv`.

**Familia confirmatoria (B = 1000, Holm sobre 5 contrastes; D > 0 favorece a KD en H1 y H2):**

| H | Estadístico | D_obs | IC | p crudo | p Holm | Decisión | Semillas |
|---|---|---|---|---|---|---|---|
| H1a | dmAP50 base − KD, PTQ INT8 | +0.0037 | IC95 [−0.0073, +0.0147] | 0.471 | 1.000 | no rechaza H0 | 2/3 positivas |
| H1b | dmAP50 base − KD, QAT INT8 | −0.0047 | IC95 [−0.0201, +0.0150] | 0.563 | 1.000 | no rechaza H0 | 0/3 positivas |
| H2a | ECE base − KD, PTQ INT8 | −0.0163 | IC95 [−0.0313, +0.0132] | 0.249 | 1.000 | no rechaza H0 | 1/3 positivas |
| H2b | ECE base − KD, QAT INT8 | −0.0080 | IC95 [−0.0269, +0.0141] | 0.425 | 1.000 | no rechaza H0 | 1/3 positivas |
| H3 | mAP50 (KD + PTQ) − (base + QAT), δ = 0.010 | −0.0190 | IC90 [−0.0329, −0.0086] | 0.847 | 1.000 | no se demuestra la no inferioridad | 1/3 con D > −δ |

- Lectura: en India, **la KD no reduce de forma significativa la pérdida de mAP por INT8** (ni con PTQ ni con QAT) ni
  mejora la calibración; los IC incluyen el 0. **KD + PTQ no alcanza a base + QAT**: su IC 90 % queda entero por
  debajo de 0 (−3.3 a −0.9 puntos de mAP@0.5) y su límite inferior está por debajo de −δ.
- Exploratorios destacados (IC 95 %): el maestro pierde ~14 puntos más que los alumnos con la PTQ de TensorRT (E08/E09,
  colapso de confianzas); FP16 no pierde (E10–E12 ≈ 0); con el control ModelOpt PTQ y con OpenVINO INT8 tampoco hay
  diferencia base vs. KD (E17, E18). Sin D10 las conclusiones no cambian (E05–E07).
- **Resultado: Fase 7 (India) completada.**

## 2026-10-21 — J3: alumnos base de Japón (seeds 0, 1, 2)

- `for s in 0 1 2; do bash scripts/train_student.sh --kd off --seed $s --dataset japan; done` →
  `runs/japan/students/student_base_s{0,1,2}`. 300 épocas cada uno, 3.74–3.78 h por corrida (estimado ~3.7 h),
  sin NaN. best.pt (fitness de Ultralytics = mAP@0.5:0.95 de val): épocas 210, 148 y 150. En las últimas 50 épocas
  la mAP@0.5:0.95 baja levemente en las 3 (−0.005 a −0.006 por 50 épocas): convergidos.
- Revalidación en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7):

| Modelo | mAP@0.5 | mAP@0.5:0.95 | D00 | D10 | D20 | D40 | mAP@0.5 sin D10 |
|---|---|---|---|---|---|---|---|
| Maestro YOLO11m | 0.5711 | 0.2765 | 0.5515 | 0.4418 | 0.7077 | 0.5833 | 0.6142 |
| base_s0 | 0.5541 | 0.2634 | 0.5138 | 0.4304 | 0.7008 | 0.5714 | 0.5953 |
| base_s1 | 0.5517 | 0.2619 | 0.5230 | 0.4177 | 0.6989 | 0.5670 | 0.5963 |
| base_s2 | 0.5529 | 0.2617 | 0.5182 | 0.4331 | 0.6899 | 0.5706 | 0.5929 |
| Base (media ± d.e.) | 0.5529 ± 0.0012 | 0.2624 ± 0.0009 | 0.5183 ± 0.0046 | 0.4271 ± 0.0082 | 0.6966 ± 0.0059 | 0.5697 ± 0.0023 | 0.5949 ± 0.0018 |

- El maestro supera a los alumnos en todas las clases: +1.8 puntos de mAP@0.5, +1.4 de mAP@0.5:0.95, +1.9 sin D10.
  A diferencia de India, la variabilidad entre semillas es muy baja (d.e. 0.001), así que la ventaja del maestro es
  clara frente al ruido.
- **Resultado: J3 completada.** Siguiente: J4a (humo y verificación KD con el maestro de Japón).

## 2026-10-22 — Fase 8: eficiencia (India)

- `powershell -ExecutionPolicy Bypass -File scripts\benchmark.ps1` (PowerShell como administrador) →
  `results/tables/efficiency.csv` (45 engines) y `efficiency_reps.csv` (135 repeticiones). Configuración en
  `configs/bench.yaml`: batch 1, imgsz 640, 3 repeticiones × (50 calentamientos + 500 medidas), imágenes de test
  precargadas, conf 0.25 / iou 0.7 en el NMS (uso real). Hashes verificados. Driver 616.92, CUDA 13.4 (driver) /
  13.0 (torch), TensorRT 10.16.1.11, OpenVINO 2026.4.0.
- Problemas resueltos antes de la medición definitiva:
  1. La comprobación de "sin carga" usaba una lectura instantánea del uso de GPU: en reposo (P8, 210 MHz) el escritorio
     de Windows marca ~10 % relativo a ese reloj bajo. Se cambió a carga efectiva (uso × reloj SM / reloj máximo),
     promediada en 5 s, y se agregó la CPU de Windows (desde WSL psutil solo ve la máquina virtual). Se comprueba
     antes de cada modelo; `--reanudar` continúa tras un aborto.
  2. Error del script: el hilo que muestreaba los relojes no se detenía en los modelos OpenVINO; los hilos acumulados
     lanzaban nvidia-smi y degradaban la latencia de CPU (15.7 → 19.3 ms en modelos idénticos). Corregido (relojes
     solo en GPU, con NVML dentro del proceso). Esa corrida se descartó entera.
  3. Con batch 1 el driver bajaba el reloj SM de forma intermitente (2730 → 1080 MHz; TRT FP32 1.56 → 3.3 ms),
     con o sin muestreo. Decisión del usuario: fijar el reloj SM en 2505 MHz (`nvidia-smi -lgc`, restablecido con
     `-rgc` al terminar) y validar cada repetición de GPU (mediana del reloj SM en 2505 ± 50 MHz; si no, se repite,
     máx. 3 reintentos). Registrado en protocol_deviations.csv.
- Medición definitiva: 43 modelos en una corrida; abortó antes de kd_s2 OpenVINO (CPU de Windows 21 % > 20 %) y los
  2 restantes se midieron con `--reanudar` minutos después. Reloj SM = 2505 MHz en las 99 repeticiones de GPU, sin
  reintentos; temperatura máx. 63 °C; potencia no disponible en WSL. Variación entre repeticiones (CV de la mediana):
  GPU mediana 0.07 % (máx. 2 %), CPU mediana 4 % (máx. 12 %).

Latencia de inferencia (mediana; media ± d.e. de 3 semillas) y FPS = 1000 / latencia media:

| Motor | Precisión | Alumno base | Alumno KD | Maestro 11m | MB alumno |
|---|---|---|---|---|---|
| TRT | FP32 | 1.686 ± 0.014 ms · 587 FPS | 1.678 ± 0.016 ms · 591 FPS | 8.615 ms · 115 FPS | 12.9 |
| TRT | FP16 | 0.866 ± 0.015 ms · 1144 FPS | 0.859 ± 0.012 ms · 1148 FPS | 2.990 ms · 332 FPS | 7.5 |
| TRT | INT8 PTQ | 0.698 ± 0.001 ms · 1413 FPS | 0.705 ± 0.013 ms · 1403 FPS | 1.921 ms · 516 FPS | 4.5 |
| TRT | INT8 ModelOpt PTQ | 0.830 ± 0.031 ms · 1190 FPS | 0.813 ± 0.006 ms · 1216 FPS | — | 4.5 |
| TRT | INT8 QAT | 0.808 ± 0.007 ms · 1224 FPS | 0.818 ± 0.006 ms · 1204 FPS | — | 4.5 |
| OV CPU | FP32 | 15.19 ± 0.25 ms · 65 FPS | 15.35 ± 0.23 ms · 64 FPS | — | 10.2 |
| OV CPU | INT8 | 8.18 ± 0.26 ms · 111 FPS | 7.89 ± 0.11 ms · 112 FPS | — | 3.2 |

- Preproceso ~0.86 ms (GPU) / 1.2 ms (CPU); postproceso (NMS) ~0.3 ms (GPU) / 0.5 ms (CPU), iguales entre modelos.
- Lectura: base y KD tienen la misma eficiencia (misma arquitectura; los adaptadores no se exportan). INT8 PTQ es
  2.4× más rápido que FP32 en GPU y 1.9× en CPU, con ~1/3 del tamaño. El INT8 con Q/DQ explícito (ModelOpt PTQ y
  QAT) es ~15 % más lento que la PTQ implícita (menos fusión de capas), un costo práctico de la QAT. En INT8 el
  preproceso ya pesa más que la inferencia en GPU.
- **Resultado: Fase 8 (India) completada.**

## 2026-10-31 — J4a: prueba de humo y verificación de la KD con el maestro de Japón

- Corrida: `bash scripts/train_student.sh --kd on --seed 0 --humo --dataset japan` (2 épocas, fraction 0.05,
  λ = 1.0, maestro `runs/japan/teacher/teacher_s0/weights/best.pt`) → `runs/japan/smoke/student_kd_s0_humo`.
- Adaptadores 1×1: canales del alumno [64, 128, 256] → maestro [256, 512, 512] (214 272 parámetros, no se guardan).
- `python -m src.train.check_kd --kd runs/japan/smoke/student_kd_s0_humo --base runs/japan/smoke/student_base_s0_humo`:
  - L_CWD finita y decreciente: 1.4119 → 1.3856 (L_det 11.44 → 10.64; escala razonable frente a L_det).
  - best.pt KD con las mismas 499 claves/formas que el base, sin claves del maestro ni de adaptadores.
  - ONNX KD y base con el mismo número de parámetros (2 624 974).
  - **RESULTADO: TODO OK.** Siguiente: J4b, piloto de λ (`bash scripts/pilot_lambda.sh japan`).

## 2026-10-31 — Fase 9: tablas y figura del paper (India)

- Nuevo `src/report/paper_tables.py` + `configs/report.yaml`. Solo lee resultados ya calculados y genera las tablas
  de resultados de `paper/main.tex` (numeración nueva del LaTeX: III partición, V FP32, VI cuantización,
  VII contrastes, VIII eficiencia) en `results/tables/paper/` (CSV, Markdown y filas LaTeX), con columnas IN y JP
  (JP en "—" hasta J9), y la figura `results/figures/map_vs_cuantizacion.{png,pdf}`.
- Tabla V (TensorRT FP32, test): maestro 0.329; base 0.310 ± 0.020; destilado 0.316 ± 0.005 de mAP@0.5.
- Tabla VI: ΔmAP@0.5 PTQ INT8 base 0.035 ± 0.009 / destilado 0.031 ± 0.007; QAT 0.006 ± 0.003 / 0.011 ± 0.009;
  maestro PTQ INT8 0.178 (su ECE no está definido: ninguna detección con confianza ≥ 0.25).
- Tabla VIII usa la latencia media (FPS = 1000 / media, D8): CPU INT8 8.98 ms (la mediana, ≈ 8.0 ms, es la que se
  citó en la entrada de la Fase 8); GPU INT8 0.71 ms frente a 1.70 ms en FP32.
- Japón: la partición (J1) ya aparece en la Tabla III; las demás columnas se llenan volviendo a ejecutar el script.
- Corrección menor: en el docstring de `src/bench/benchmark.py` había un carácter de retroceso (`\b` de
  `scripts\benchmark.ps1`); se volvió cadena raw.

## 2026-10-31 — Decisiones: PRISMA, extensión del paper y J8

- El paper (`paper/main.tex`, LaTeX) conserva PRISMA 2020 en los apéndices; límite de 10 páginas de contenido sin
  contar apéndices. La fuente de verdad es este repositorio; las correcciones al paper las aplica el usuario más
  adelante (lista guardada, pendiente de su aviso).
- J8 (eficiencia en Japón): se mantiene en el plan solo como verificación, al final y sin prioridad. El paper reporta
  la eficiencia una vez (India); la J8 da la diferencia relativa de latencia Japón vs. India para respaldarlo.
- README: se agregaron las tablas III, V, VI, VII y VIII de India y la figura de la Fase 9.

## 2026-10-31 — J4b: piloto de λ en Japón

- Corrida: `bash scripts/pilot_lambda.sh japan` (λ ∈ {0.5, 1.0, 2.0}, seed 0, 50 épocas, maestro YOLO11m de Japón);
  ~1.48 h por corrida (4.4 h en total). Revalidación de best.pt en val (batch 8, conf 0.001, iou 0.7):

| λ | L_CWD época 1 → 50 | ¿Baja? | λ·L_CWD / L_det (final) | NaN | val mAP@0.5 | **val mAP@0.5:0.95** | AP@0.5 D40 | mAP@0.5 sin D10 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 1.414 → 0.397 | sí | 4.2 % | no | 0.5169 | 0.2424 | 0.5091 | 0.5582 |
| **1.0** | 1.372 → 0.346 | sí | 7.4 % | no | 0.5260 | **0.2500** | 0.5246 | 0.5683 |
| 2.0 | 1.308 → 0.302 | sí | 13.0 % | no | 0.5279 | 0.2462 | 0.5088 | 0.5641 |

- Regla preespecificada (mayor mAP@0.5:0.95 de validación) → **λ = 1.0**, igual que en India. Fijado en
  `configs/japan/kd.yaml`. λ = 1.0 también gana en AP de D40 y en mAP sin D10; λ = 2.0 tiene la mayor mAP@0.5 por
  0.002.
- Escala de L_CWD razonable frente a L_det (4–13 %) y decreciente en las tres corridas, como en India.
- Las diferencias son pequeñas (0.4–0.8 puntos de mAP@0.5:0.95, con una sola semilla y 50 épocas, curvas aún
  subiendo); se aplica la regla tal cual, sin reinterpretarla.
- Siguiente: J4c, alumnos KD s0–s2 de Japón (~27 h; ~8.9 h por semilla según el piloto).

## 2026-10-31 — Figuras de apoyo para la presentación

- `python -m src.report.figuras_presentacion` (configuración en `configs/report.yaml`, sección `presentacion`) →
  `results/figures/presentacion/`: diagrama de flujo, diagrama de fiabilidad (India, base vs. KD en TRT FP32, PTQ
  INT8 y QAT INT8, mismas predicciones y parámetros del ECE), mAP@0.5 frente a latencia (GPU y CPU), distribución de
  clases (India y Japón) y activaciones del maestro frente al alumno base_s0.
- Para la última se recalcularon los rangos de activación (100 imágenes de calibración; el diagnóstico del
  2026-10-18 solo los imprimió) y se guardaron en `results/tables/activaciones_maestro_alumno.csv`. Reproduce el
  diagnóstico: cociente máx/p99.99 de hasta 37 en la cabeza del maestro (model.23.cv3.2.1.1: máx 474 frente a 12.8)
  y de 2.4 como máximo en el alumno.
- Observación del diagrama de fiabilidad: en FP32 los alumnos son subconfiados (acierto > confianza en casi todos
  los intervalos); la QAT los acerca a la diagonal, lo que explica su menor ECE.

## 2026-11-01 — Corrección: mecanismo del hallazgo PTQ-MO

- La explicación "la ganancia de ModelOpt viene de los pesos por canal" no está respaldada por los datos.
  `engine_layers.csv` (6 alumnos): la PTQ implícita y PTQ-MO/QAT cuantizan casi las mismas convoluciones (79 frente a
  81 de 88 con pesos INT8), pero el esquema Q/DQ de ModelOpt deja más cómputo en FP16: ~41 % de las capas de cómputo
  en INT8 (40.0–41.5 %) frente a ~65 % (64.8–68.0 %) con la PTQ implícita; FP16 ~38 % frente a ~18 %. Los
  porcentajes no son estrictamente comparables (148 frente a 122 capas de cómputo, por distinta fusión).
- Redacción corregida en README, `presentacion_desarrollo.md`, fuente de la presentación y paper (Discusión P3 y
  Conclusiones, a pedido del usuario): "Q/DQ explícito de ModelOpt", sin atribuir la causa a los pesos por canal; el
  mecanismo queda como observación descriptiva, no aislada. Sin cambios en resultados ni en la estadística.

## 2026-11-02 — Figura del pipeline para el paper

- `python -m src.report.figura_pipeline` (configuración en `configs/report.yaml`, sección `pipeline`) →
  `results/figures/pipeline.{pdf,png}`: diagrama de los seis bloques (datos, entrenamiento, cuantización,
  evaluación, estadística y eficiencia) a lo ancho de la página (figure* de IEEE, 7.16 × 3.5 in). Solo conteos de
  diseño (45 modelos, 52 evaluaciones, B = 1 000, etc.) y tamaños de los conjuntos de IN y JP; ningún resultado.

## 2026-11-02 — Replanteamiento de preguntas e hipótesis (P1–P5 ↔ H1–H5)

- Problema detectado: las preguntas originales (P1 pérdida, P2 calibración, P3 KD + PTQ frente a base + QAT) no
  respondían la pregunta principal, "¿la KD mejora el modelo cuantizado?": solo medían la robustez (pérdida), no el
  nivel tras cuantizar; además P2 decía "conserva" y H2 medía el ECE absoluto en INT8.
- Decisión del usuario (opción B): objetivo general y OE reescritos; una pregunta por objetivo (P1 FP32, P2 nivel
  cuantizado, P3 pérdida, P4 calibración, P5 KD + PTQ frente a base + QAT) y hipótesis Pk ↔ Hk. La familia
  confirmatoria es la misma (5 contrastes, mismos estadísticos, α, δ y B), solo renombrada: H1a → H3a, H1b → H3b,
  H2a → H4a, H2b → H4b, H3 → H5. Nuevas exploratorias (IC 95 %, sin p): H1 (KD − base en FP32), H2a/H2b (KD − base
  cuantizados con PTQ/QAT) y H4c/H4d (diferencia en el aumento del ECE al cuantizar). Agregadas después de ver test
  en India y antes en Japón: registrado en `protocol_deviations.csv`.
- Cambios: CLAUDE.md (objetivos, tabla OE–P–H y D7), `configs/stats.yaml` y `configs/japan/stats.yaml` (sección
  `hipotesis` con pregunta, objetivo, tipo y contraste; `ic_h3` → `ic_no_inferioridad`), `src/eval/bootstrap.py`
  (contrastes nuevos; Holm solo sobre las confirmatorias; `hypothesis_tests.csv` con columnas pregunta, objetivo,
  tipo, contraste y antes), `src/report/paper_tables.py` (Tabla VII por pregunta), figuras del pipeline y de flujo,
  README, paper (objetivos, preguntas, análisis estadístico, Tabla VII, resultados, discusión, conclusiones y
  resumen; compila sin errores) y `presentacion_parcial.pptx`.
- `python -m src.eval.bootstrap` (log `runs/logs/bootstrap_india_20261102.log`, 749 s): reproducción de Ultralytics
  OK (máx. |Δ| = 0.000005); 0 réplicas con clases ausentes. Las 5 confirmatorias dan exactamente los mismos p crudos
  que el 2026-10-20 (0.471, 0.563, 0.249, 0.425, 0.847; Holm 1.0 en todas); E01–E18 y descriptive.csv idénticos.
  Se borraron las distribuciones con nombres viejos (H1a…H3.npy) y se generaron H1…H5.npy.

| P | H | Tipo | D | IC | Semillas |
|---|---|---|---|---|---|
| P1 | H1 | expl. | +0.006 | IC95 [−0.014, +0.016] | 2/3 |
| P2 | H2a | expl. | +0.010 | IC95 [−0.007, +0.019] | 3/3 |
| P2 | H2b | expl. | +0.001 | IC95 [−0.015, +0.013] | 1/3 |
| P3 | H3a | conf. | +0.004 | IC95 [−0.007, +0.015] | 2/3 |
| P3 | H3b | conf. | −0.005 | IC95 [−0.020, +0.015] | 0/3 |
| P4 | H4a | conf. | −0.016 | IC95 [−0.031, +0.013] | 1/3 |
| P4 | H4b | conf. | −0.008 | IC95 [−0.027, +0.014] | 1/3 |
| P4 | H4c | expl. | −0.007 | IC95 [−0.031, +0.021] | 1/3 |
| P4 | H4d | expl. | +0.001 | IC95 [−0.027, +0.018] | 2/3 |
| P5 | H5 | conf. | −0.019 | IC90 [−0.033, −0.009] | 1/3 > −δ |

- Lectura: con PTQ el alumno KD queda por encima del base en las 3 semillas (H2a), pero el IC incluye el 0 y la
  ventaja viene sobre todo de la que ya tenía en FP32 (H2 = H1 + H3: +0.010 ≈ +0.006 + 0.004); con QAT desaparece.
  El aumento del ECE al cuantizar es similar en ambos alumnos (H4c, H4d).
- Japón: J7 usará la misma tabla de hipótesis (todas preespecificadas antes de ver su test).

## 2026-11-02 — Ejemplos de detección para la presentación (India)
- `python -m src.report.figura_detecciones` (WSL; configuración en `configs/report.yaml`, sección `detecciones`). No
  vuelve a correr modelos: dibuja las predicciones de prueba de la Fase 6 (`runs/eval/*/predictions.json`) con
  conf ≥ 0.25; acierto = IoU ≥ 0.5 y misma clase, emparejamiento greedy por confianza (reglas del ECE).
- Semilla por grupo = mAP@0.5 mediana en TRT FP32: base s1 (0.316), KD s2 (0.314); maestro s0.
- Imágenes por nivel de exactitud (decisión del usuario; la primera selección, por más baches / más clases / más
  pérdida con PTQ, se descartó porque ningún modelo detectaba bien): F1 por imagen = 2·aciertos / (detecciones +
  cajas reales), promediado sobre los 4 modelos mostrados, entre las 122 imágenes de prueba con ≥ 3 cajas reales
  (F1 de 0 a 0.90, mediana 0.36; 11 con F1 = 0). Alta = máximo: India_001783 (0.90); media = la más cercana a la
  mediana: India_001156 (0.35); baja = la más cercana al percentil 10: India_003936 (0.08).
- Comparaciones (decisión del usuario): base frente a KD con PTQ INT8 y con QAT INT8, más la verdad de terreno. Una
  figura por comparación e imagen (GT | base | KD): 6 figuras
  `results/figures/presentacion/detecciones_{kd_ptq,kd_qat}_{imagen}.png`, en el anexo de `presentacion_parcial.pptx`.
  Conteos en `results/tables/detecciones_seleccion.csv`. Aciertos / FP en las 3 imágenes (14 cajas reales):
  base PTQ INT8 3/0, KD PTQ INT8 7/4; base QAT 6/7, KD QAT 4/6. Son ilustrativas, no evidencia estadística.
- El título de cada panel incluye las métricas del modelo en toda la prueba (metrics.csv): mAP@0.5, ΔmAP frente a su
  FP32 (mismo motor), ECE y AP@0.5 de D40. Son de la semilla mostrada, no la media de 3 (p. ej., ECE con PTQ INT8:
  base s1 0.045, KD s2 0.188, frente a medias de 0.096 y 0.113).

## 2026-11-02 — Paper: secciones IV–VII reescritas y figura de activaciones
- A pedido del usuario se reescribieron Materiales y métodos, Resultados, Discusión y Conclusiones de `paper/main.tex`
  siguiendo el pipeline de la presentación (respaldo: `paper/main_antes_reescritura_20261102.tex`). Nuevos: Fig. 1
  (pipeline), Tabla II (entorno + configuración, fusión de las antiguas II y IV), Tabla IV (preguntas e hipótesis) y
  Fig. 3 (activaciones del maestro frente al alumno). Las tablas III y V–VIII se mantienen tal como las genera
  `src.report.paper_tables`.
- `python -m src.report.paper_tables` genera además `results/figures/activaciones_maestro_alumno.{png,pdf}` (una
  columna) desde `results/tables/activaciones_maestro_alumno.csv`; las tablas del paper no cambiaron.
- Corrección: las capas de cómputo de los alumnos en INT8 con la PTQ implícita son el 65–68 % (antes decía 63–68 %,
  que mezclaba el porcentaje de todas las capas).
- (mismo día) La tabla de preguntas e hipótesis se movió de la sección IV-F a un Apéndice C ampliado (OE → P → H,
  diferencia D, contraste y tipo), por espacio y a pedido del usuario; IV-F nombra ahora las cinco confirmatorias en
  el texto. Introducción: se aclaró que OE2 da lugar a P2 y P3 y que OE5 es descriptivo, y se mencionan los apéndices.
- (mismo día) Apéndice D del paper, "Ejemplos de detección": una figura de página completa
  (`results/figures/detecciones_paper.{png,pdf}`, generada por `src.report.figura_detecciones`, sección
  `detecciones.paper` de `configs/report.yaml`) con 3 imágenes de prueba (exactitud alta, media y baja) × verdad de
  terreno, base y destilado con PTQ y con QAT INT8 (15 paneles). Se cita desde Resultados V-B.

## 2026-11-25 — J4c: alumnos KD de Japón (seeds 0, 1, 2; λ = 1.0, τ = 1.0)

- `for s in 0 1 2; do bash scripts/train_student.sh --kd on --seed $s --dataset japan; done` (lanzado por el usuario
  el 2026-11-23) → `runs/japan/students/student_kd_s{0,1,2}`. 300 épocas cada uno, 8.55 / 8.66 / 8.92 h (estimado
  ~8.9 h), sin NaN, sin reanudaciones. best.pt (fitness = mAP@0.5:0.95 de val por época): épocas 165, 169 y 101; en
  las últimas 50 épocas la mAP@0.5:0.95 de val baja levemente (−0.005 a −0.006), como en los alumnos base.
- L_CWD: 1.37–1.38 (época 1) → 0.41 (época 50) → 0.36 (época 200) → 0.34 (época 300) en las 3 semillas; al final
  λ·L_CWD ≈ 10.4–10.8 % de L_det (India: 11.4 %).
- `python -m src.train.check_kd` (KD frente al base de la misma semilla): **TODO OK** en las 3. L_CWD finita y
  decreciente; best.pt KD con 499 tensores, iguales en claves y formas al base (sin adaptadores ni maestro); ONNX de
  2 624 974 parámetros en ambos.
- Revalidación en VALIDACIÓN (imgsz 640, batch 8, conf 0.001, iou 0.7; mismo procedimiento que J3, cuyos valores de
  los alumnos base y del maestro se reprodujeron exactamente):

| Modelo | mAP@0.5 | mAP@0.5:0.95 | D00 | D10 | D20 | D40 | mAP@0.5 sin D10 | mAP@0.5:0.95 sin D10 |
|---|---|---|---|---|---|---|---|---|
| Maestro YOLO11m | 0.5711 | 0.2765 | 0.5515 | 0.4418 | 0.7077 | 0.5833 | 0.6142 | 0.3093 |
| kd_s0 | 0.5555 | 0.2666 | 0.5103 | 0.4274 | 0.6986 | 0.5858 | 0.5982 | 0.2988 |
| kd_s1 | 0.5489 | 0.2595 | 0.5106 | 0.4339 | 0.6953 | 0.5557 | 0.5872 | 0.2889 |
| kd_s2 | 0.5488 | 0.2615 | 0.5143 | 0.4231 | 0.7019 | 0.5558 | 0.5907 | 0.2932 |

| Métrica (val, media ± d.e.) | Alumnos base | Alumnos KD | KD − base | KD − base por semilla (s0, s1, s2) |
|---|---|---|---|---|
| mAP@0.5 | 0.5529 ± 0.0012 | 0.5510 ± 0.0039 | −0.0019 | +0.001, −0.003, −0.004 |
| mAP@0.5:0.95 | 0.2624 ± 0.0009 | 0.2625 ± 0.0036 | +0.0002 | +0.003, −0.002, −0.000 |
| AP@0.5 D40 | 0.5697 ± 0.0023 | 0.5657 ± 0.0174 | −0.0039 | +0.014, −0.011, −0.015 |
| mAP@0.5 sin D10 | 0.5949 ± 0.0018 | 0.5920 ± 0.0056 | −0.0028 | +0.003, −0.009, −0.002 |
| mAP@0.5:0.95 sin D10 | 0.2939 ± 0.0014 | 0.2936 ± 0.0049 | −0.0002 | +0.004, −0.005, +0.001 |

- Lectura (descriptiva, en val; no es un contraste del paper): en Japón la KD **no mejora** al alumno en FP32
  (diferencias de ±0.003, del orden del ruido entre semillas) y, a diferencia de India, **no reduce la variabilidad**:
  la d.e. del KD es mayor que la del base (mAP@0.5:0.95 0.0036 frente a 0.0009), aunque ambas son pequeñas. Ningún
  alumno KD alcanza al maestro (−1.4 a −2.2 puntos de mAP@0.5). Esto ya se anticipaba (los alumnos base de Japón eran
  muy estables) y no cambia el protocolo: el test de Japón sigue sin mirarse hasta J6.
- **Resultado: J4c completada.** Siguiente: J5 (PTQ, `bash scripts/export_all.sh --dataset japan`) y J5b (QAT).

## 2026-11-25 — Exploratorio D4: sensibilidad de la PTQ INT8 al conjunto de calibración (India)

- Planificado en D4 (después de la Fase 6). `python -m src.quant.sensibilidad_calib` (config
  `configs/sensibilidad_calib.yaml`). Dos conjuntos nuevos de 500 imágenes de TRAIN, semillas 43 y 44, con la misma
  regla que `prepare_dataset.py` (estratificación iterativa por clase + fondo, ajuste a 500 con fondo); antes se
  comprobó que la regla con la semilla 42 reproduce exactamente `data/splits/calib.txt`. Listas en
  `data/splits/calib_s{43,44}.txt` y `configs/calib_s{43,44}.yaml`. Solapamiento con el original: 51 y 47 imágenes.
- base_s0 y kd_s0 recalibrados en TensorRT INT8 (implícita, MinMax) y OpenVINO INT8 (NNCF), mismo exportador y
  parámetros que la Fase 5 → `runs/exports_calib/` (8 modelos, registrados con su huella en engines.csv; la
  eficiencia no los mide). Evaluados en test con el protocolo D6 (`runs/eval_calib/`). ΔmAP = FP32 − INT8 en el mismo
  motor, con el FP32 de `results/metrics.csv`. El conjunto 42 son los resultados de la Fase 6. Tabla:
  `results/tables/sensibilidad_calibracion.csv`.

| Motor | Modelo | ΔmAP@0.5 (42 / 43 / 44) | Rango | ECE (42 / 43 / 44) | Capas de cómputo INT8 (%) |
|---|---|---|---|---|---|
| TensorRT | base_s0 | 0.039 / 0.040 / 0.032 | 0.007 | 0.088 / 0.107 / 0.082 | 68.0 / 64.8 / 71.3 |
| TensorRT | kd_s0 | 0.024 / 0.029 / 0.031 | 0.007 | 0.081 / 0.058 / 0.115 | 64.8 / 71.3 / 71.3 |
| OpenVINO | base_s0 | 0.012 / 0.005 / 0.006 | 0.007 | 0.070 / 0.076 / 0.080 | — |
| OpenVINO | kd_s0 | −0.004 / 0.003 / 0.000 | 0.006 | 0.107 / 0.091 / 0.092 | — |

| Motor | ΔmAP base − ΔmAP KD, semilla 0 (42 / 43 / 44) |
|---|---|
| TensorRT | +0.015 / +0.011 / +0.001 |
| OpenVINO | +0.016 / +0.002 / +0.006 |

- Lectura (exploratoria, una sola semilla de entrenamiento, sin valor p):
  - Cambiar las 500 imágenes de calibración mueve el ΔmAP@0.5 de cada modelo hasta 0.007 en ambos motores. En
    TensorRT la pérdida sigue siendo de ~3 puntos con cualquier conjunto: el hallazgo de la PTQ implícita no depende
    del conjunto de calibración.
  - La diferencia base − KD de la semilla 0 (que en India entra en H3a) es positiva con los 3 conjuntos, pero su
    tamaño va de +0.001 a +0.015: la variación por calibración es del mismo orden que el efecto de la KD. Es una
    fuente de incertidumbre que el bootstrap sobre imágenes no captura; refuerza la lectura de que la KD no reduce la
    pérdida de forma apreciable.
  - El ECE de los modelos INT8 de TensorRT es muy sensible al conjunto (kd_s0: 0.058 a 0.115), más que el ΔmAP.
    Comparaciones de ECE entre alumnos (H4a/H4b) deben leerse con esa cautela.
  - TensorRT elige distinta proporción de capas en INT8 según el conjunto (64.8 a 71.3 %): al cambiar las escalas
    cambia la selección de capas por velocidad.
  - Coincidencia verificada: kd_s0 TensorRT con 43 y 44 da la misma mAP@0.5:0.95 al quinto decimal (0.113832 frente a
    0.113828); son motores distintos (huellas distintas, 34 580 frente a 28 954 detecciones).
- Aviso inocuo en el log: Ultralytics intenta instalar `faster-coco-eval` (no hay pip en el entorno) para su
  evaluación COCO adicional; las métricas salen de su cálculo interno, igual que en la Fase 6.

## 2026-11-25 — J5: PTQ de Japón (`bash scripts/export_all.sh --dataset japan`)

- 33 exportaciones OK (11:13–12:33, ~1.3 h), sin errores: 6 alumnos × {TRT FP32, FP16, INT8; OV FP32, INT8} y maestro
  TRT {FP32, FP16, INT8}. Calibración verificada: 500 imágenes de train de Japón, ninguna de val/test.
- Registradas con SHA-256 en `results/tables/engines.csv` (compartido, filas `runs/japan/...`);
  `engines_registry --verificar`: 86 engines sin cambios (45 India + 8 sensibilidad + 33 Japón).
- Tamaños iguales a India: TRT FP32 12.8 MB, FP16 7.4 MB, INT8 4.5 MB; OV FP32 10.2 MB, INT8 3.2 MB; maestro INT8 21.9 MB.
- Capas de cómputo en INT8 (TensorRT, `results/japan/tables/engine_layers.csv`): alumnos 64.8–68.0 % (India 64.8–68.0 %),
  maestro 74.1 % (India 71.4 %). NNCF ignoró los mismos 34 nodos de la cabeza que en India.
- Siguiente: J5b, QAT (`bash scripts/qat.sh --dataset japan`).

## 2026-11-25 — J5b: QAT de Japón (`bash scripts/qat.sh --dataset japan`)

- 6 controles ModelOpt PTQ + 6 QAT exportados a TensorRT INT8, sin errores (12:59 → 23:08, ~10.1 h en total). Calibración ModelOpt
  (INT8_DEFAULT_CFG, 'max') con las 500 imágenes de `configs/japan/calib.yaml`. `configs/japan/qat.yaml` idéntico al de
  India salvo rutas (config congelada D5: 30 épocas, lr0 0.001, warmup 0, mosaic 0, AMP).
- Ajuste fino: 30 épocas cada uno, 1.48–1.66 h (India 1.06–1.08 h; × 1.4 por el tamaño del dataset), sin NaN.
- Val mAP@0.5 (época 1 → máx): base 0.521–0.533 → 0.531–0.535; KD 0.527–0.539 → 0.531–0.539. Como en India, el máximo de
  mAP@0.5:0.95 suele estar en las primeras épocas (época 1 en 4 de 6 corridas; India 2 de 6): el ajuste fino aporta
  poco sobre la calibración inicial y best.pt queda cerca del punto de partida.
- Capas de cómputo en INT8 (Q/DQ explícito): 40.4–43.4 % (India 40.0–41.5 %). Engines registrados: 98 verificados,
  hashes sin cambios.
- Siguiente: J6, evaluación en test (`bash scripts/evaluate.sh --dataset japan`).

## 2026-11-25 — J6: evaluación en TEST de Japón (`bash scripts/evaluate.sh --dataset japan`)

- 52 evaluaciones (7 .pt + 45 exportaciones), sin errores; `results/japan/metrics.csv`, `results/japan/tables/delta_map.csv`.
- Consistencia .pt FP32 vs TRT FP32: OK en los 7 modelos (|Δ mAP@0.5| ≤ 0.0003).
- mAP@0.5 en test (media ± d.e., 3 semillas):

| Motor / precisión | Base | KD | Maestro |
|---|---|---|---|
| TRT FP32 | 0.517 ± 0.002 | 0.513 ± 0.010 | 0.553 |
| TRT FP16 | 0.517 ± 0.003 | 0.513 ± 0.009 | 0.552 |
| TRT PTQ INT8 | 0.495 ± 0.012 | 0.496 ± 0.010 | 0.316 |
| TRT PTQ-MO INT8 | 0.511 ± 0.009 | 0.504 ± 0.005 | — |
| TRT QAT INT8 | 0.500 ± 0.006 | 0.503 ± 0.007 | — |
| OV FP32 | 0.517 ± 0.002 | 0.513 ± 0.009 | — |
| OV INT8 | 0.517 ± 0.002 | 0.521 ± 0.005 | — |

- ΔmAP@0.5 (FP32 − cuantizado): PTQ INT8 base 0.022 ± 0.011 / KD 0.018 ± 0.019; QAT base 0.016 ± 0.005 / KD 0.010 ± 0.003;
  PTQ-MO base 0.006 ± 0.008 / KD 0.009 ± 0.006. ECE: QAT 0.088 (base) y 0.086 (KD) frente a ~0.139 en FP32.
- Diferencia con India: en Japón la QAT queda por DEBAJO de su control PTQ-MO en mAP@0.5 (base −0.010, KD −0.002;
  India ≈ 0), aunque mejora el ECE como en India.
- Maestro PTQ INT8: ΔmAP@0.5 0.237 (India 0.178); mismo mecanismo ya diagnosticado (valores atípicos de activación en
  la cabeza con calibración MinMax). D20 cae de 0.697 a 0.080.
- ALERTA (avisada al usuario): OV INT8 > OV FP32 en los alumnos KD s1 (+0.017 mAP@0.5) y s2 (+0.008); la ganancia está
  en D40 (AP@0.5 0.521 → 0.587 en s1; 0.538 → 0.571 en s2; 361 instancias en test). El número de detecciones y la
  confianza media de D40 casi no cambian (27 486 → 28 673; 0.029 en ambos): es un reordenamiento de confianzas, no
  más detecciones. En los alumnos base no ocurre (|Δ| ≤ 0.001). OpenVINO no entra en la familia confirmatoria.

## 2026-11-26 — J7: estadística D7 de Japón (`python -m src.eval.bootstrap --dataset japan`)

- B = 1000 remuestreos de las 1 565 imágenes de test (semilla 42, mismos índices para los 52 modelos), 52 min en CPU.
  Réplica sin remuestreo: reproduce la mAP de Ultralytics (peor caso |Δ| = 0.000005). Réplicas con clase ausente: 0.
- Salidas: `results/japan/tables/hypothesis_tests.csv`, `results/japan/tables/exploratory.csv`, `results/japan/bootstrap/`.

| H | Tipo | D obs. | IC | p (Holm) | Decisión | Semillas |
|---|---|---|---|---|---|---|
| H1 | expl. | −0.004 | IC95 [−0.013, +0.007] | — | — | 1/3 |
| H2a | expl. | +0.001 | IC95 [−0.010, +0.011] | — | — | 1/3 |
| H2b | expl. | +0.002 | IC95 [−0.007, +0.013] | — | — | 2/3 |
| H3a | conf. | +0.004 | IC95 [−0.003, +0.010] | 0.566 | no rechaza H0 | 2/3 |
| H3b | conf. | +0.006 | IC95 [−0.001, +0.013] | 0.388 | no rechaza H0 | 3/3 |
| H4a | conf. | −0.025 | IC95 [−0.035, −0.014] | 0.005 | **rechaza H0 (en contra de la KD)** | 1/3 |
| H4b | conf. | +0.003 | IC95 [−0.006, +0.015] | 0.655 | no rechaza H0 | 2/3 |
| H4c | expl. | −0.025 | IC95 [−0.034, −0.015] | — | — | 1/3 |
| H4d | expl. | +0.003 | IC95 [−0.006, +0.014] | — | — | 1/3 |
| H5 | conf. | −0.005 | IC90 [−0.014, +0.004] | 0.566 | no se demuestra la no inferioridad | 2/3 |

- H4a es el primer contraste confirmatorio que rechaza H0 (en India ninguno), y en dirección contraria a la hipótesis:
  tras la PTQ INT8 el alumno KD queda PEOR calibrado que el base. No es consistente entre semillas (2 de 3 en esa dirección; s0 al revés): lo producen
  los alumnos base s1 y s2, cuyo ECE MEJORA con la PTQ implícita (0.143 → 0.079 y 0.153 → 0.091), mientras los KD casi
  no cambian (0.124 → 0.128, 0.159 → 0.131). El bootstrap solo remuestrea imágenes de test, no la variabilidad entre
  semillas ni la del conjunto de calibración (exploratorio D4: el ECE de TRT INT8 varió 0.058–0.115 con el conjunto).
  Interpretarlo con esa cautela.
- Exploratorios destacados: dmAP@0.5:0.95 menor en KD con PTQ (E03 +0.006 [+0.002, +0.009]) y QAT (E04 +0.003
  [+0.000, +0.007]); maestro PTQ INT8 pierde 0.215 más que los alumnos (E08); FP16 sin pérdida (E10–E12).

## 2026-11-26 — J8: eficiencia de Japón, solo verificación frente a India (`scripts\benchmark.ps1 --dataset japan`)

- 45 engines de Japón (hash verificado), 3 repeticiones × (50 + 500), reloj SM fijado y validado (2505 MHz en todas las
  repeticiones de GPU), 0 reintentos, sistema sin carga antes de cada modelo. `results/japan/tables/efficiency.csv`.
- Latencia media de inferencia, Japón vs. India (media por grupo; diferencia relativa):

| Modelo | Motor / precisión | India (ms) | Japón (ms) | Dif. media | Máx. |dif.| individual |
|---|---|---|---|---|---|
| Alumnos | TRT FP32 | 1.697 | 1.700 | +0.2 % | 1.6 % |
| Alumnos | TRT FP16 | 0.873 | 0.870 | −0.3 % | 4.1 % |
| Alumnos | TRT PTQ INT8 | 0.710 | 0.717 | +0.9 % | 3.3 % |
| Alumnos | TRT PTQ-MO INT8 | 0.832 | 0.848 | +2.0 % | 13.5 % |
| Alumnos | TRT QAT INT8 | 0.824 | 0.839 | +2.0 % | 12.8 % |
| Maestro | TRT FP32 / FP16 / INT8 | 8.683 / 3.012 / 1.940 | 8.537 / 2.999 / 1.931 | −1.7 / −0.4 / −0.5 % | — |
| Alumnos | OV FP32 | 15.55 | 16.00 | +2.9 % | 4.7 % |
| Alumnos | OV INT8 | 8.98 | 9.48 | +5.6 % | 8.7 % |

- Conclusión para el paper (D9, opción 2): por motor y precisión, la latencia media de Japón difirió de la de India
  menos de 6 % (TensorRT ≤ 2 %; OpenVINO +2.9 % y +5.6 %). Los dos casos individuales > 10 % (Q/DQ: kd_s2 PTQ-MO
  0.935 ms, base_s1 QAT 0.923 ms) son propios de esos engines, no ruido de medición (d.e. entre repeticiones ≤ 0.004 ms):
  TensorRT elige tácticas distintas al construir cada engine. Las tablas del paper no cambian.

## 2026-11-26 — J9: tablas y figuras India + Japón (`python -m src.report.paper_tables`)

- `results/tables/paper/` (CSV, Markdown y LaTeX): Tabla III (partición IN/JP), V (FP32), VI (ΔmAP y ECE por método, IN y JP),
  VII (contrastes IN y JP) y VIII (eficiencia, solo India según D9). Figuras `results/figures/map_vs_cuantizacion` (India)
  y `results/japan/figures/map_vs_cuantizacion` (Japón).
- Figura: la leyenda se movió fuera de los ejes (en Japón tapaba los puntos de PTQ INT8); afecta también a la de India
  (solo posición de la leyenda).
- Tabla VII, columna "Rep." (criterio fijado antes: confirmatoria significativa, o exploratoria con IC sin el 0, y mismo
  signo en ambos datasets): ningún contraste se replica. El único significativo, H4a en Japón, no lo es en India.
- Síntesis entre datasets: en ninguno la KD mejora al alumno en FP32 de forma concluyente (IN +0.006, JP −0.004), ni
  reduce la pérdida por PTQ (H3a +0.004 en ambos, no significativo), ni mejora el ECE tras cuantizar; la QAT baja el
  ECE en ambos. H5: base + QAT sigue por encima de KD + PTQ (IN −0.019, JP −0.005).
- Pipeline de Japón completo (J1–J9). Pendiente: `\pend{...}` del paper (cuando el usuario lo pida) y el deck.

## 2026-11-26 — Análisis por clase para la presentación final (descriptivo, ambos datasets)

- `python -m src.report.analisis_clases` (`configs/analisis_clases.yaml`): distribución de clases, AP por clase, matriz
  de confusión y P/R/F1 por clase (macro-F1) a confianza ≥ 0.25 e IoU ≥ 0.5 (mismo emparejamiento que el ECE), para
  maestro FP32 y alumnos en TRT FP32, PTQ INT8 y QAT INT8. Usa las predicciones de test ya guardadas.
- Control: la diagonal de las 38 matrices reproduce exactamente los aciertos del ECE de metrics.csv.
- Hallazgos: el error dominante es no detectar (48–68 % de los daños reales), no confundir clases (1–2 %). La PTQ de
  TensorRT en India reduce el recall (macro 0.303 → 0.240 en base; D40 0.329 → 0.250) sin cambiar la precisión; la QAT
  lo recupera. En Japón la cuantización casi no cambia el reparto de errores.
- Salidas: `results/{,japan/}tables/analisis_clases/`, `results/figures/presentacion_final/`, `presentacion_final.md`.
  Desviación registrada en `protocol_deviations.csv` (descriptivo, después de ver test).

## 2026-11-27 — Sección de hipótesis de la presentación final

- `presentacion_final.md` reorganizado: 1. Dataset (los 4 puntos del análisis por clase) y 2. Hipótesis (cómo se
  contrastan, resultados por hipótesis y dataset con D por semilla, conclusión de cada pregunta y conclusión general).
- `python -m src.report.figuras_hipotesis` (`configs/figuras_hipotesis.yaml`): gráfico de bosque de todas las
  hipótesis (IN y JP, con D por semilla), distribuciones bootstrap de las 5 confirmatorias, descomposición H2 = H1 + H3,
  pérdida por semilla (P3) y ECE por semilla (P4). Solo lee resultados ya calculados.

## 2026-11-28 — Paper actualizado con Japón y revisión general (a pedido del usuario)

- `paper/main.tex` (fuera de git; respaldo `paper/main_antes_japon_20261128.tex`): sin `\pend` pendientes. Resumen,
  materiales (horas de GPU 56 IN + 59 JP, controlador por dataset), métodos (análisis descriptivos posteriores),
  Tablas IV–VI con Japón (pasadas a ancho completo), Fig. 2 con India y Japón, Fig. 4 gráfico de bosque, nuevas
  subsecciones "Análisis por clase y tipos de error" (Tabla VII) y "Sensibilidad al conjunto de calibración",
  Discusión y Conclusiones reescritas para ambos datasets.
- Compila sin errores ni cajas desbordadas: contenido hasta la mitad de la pág. 13 (límite acordado de 14 en esta
  versión), 18 págs. con apéndices.
- Corrección de redacción: H4a de Japón la apoyan 2 de 3 semillas (s1, s2), no 1 de 3; corregido en README, CLAUDE.md,
  LOG y presentacion_final.md.

## 2026-12-02 — Paper: DOIs en las referencias y correcciones (a pedido del usuario)

- Observación recibida: la mayoría de las referencias no mostraba DOI. Causa: IEEEtran.bst ignora el campo `doi`
  (incluso las 11 entradas que ya lo tenían no lo imprimían). Se creó `paper/IEEEtran_doi.bst`, copia local que
  imprime "…, año, doi: 10.xxxx." (formato IEEE), y `main.tex` usa `\bibliographystyle{IEEEtran_doi}`.
- `paper/refs.bib`: 24 DOIs nuevos, verificados uno por uno en Crossref (artículos) y DataCite (arXiv, 10.48550)
  comparando el título registrado; 38 de 45 referencias con DOI. Sin DOI registrado: Holm (1979), Chen et al.
  (NeurIPS 2017), Cong et al. (Eng. Lett.) y el software (Ultralytics, TensorRT, OpenVINO, ModelOpt).
- Metadatos corregidos contra Crossref: páginas de CWD (5291–5300) y de Cho y Hariharan (4793–4801); SHE-YOLO ya
  publicado (vol. 235, núm. 30, pp. 8553–8586); volumen y número de Naeini et al.
- Texto: errata "depliegue", puntuación y una oración partida en la Introducción; la frase sobre Karjol y Hanna en la
  Brecha ahora indica la pérdida casi igual (0.030 frente a 0.031). Compila sin errores; contenido hasta la pág. 13.

## 2026-12-02 — Notebook de pruebas de los modelos (a pedido de los revisores)

- `notebooks/pruebas_modelos.ipynb` (generado por `notebooks/generar_notebook.py`): todas las pruebas ejecutables sin
  entrenar ni medir latencia, con el código visible y autocontenido: datos por clase, inventario y huellas SHA-256,
  evaluación en test (D6), consistencia y pérdida por cuantización, ECE y diagrama de fiabilidad, análisis por clase
  y bootstrap con las 10 hipótesis y Holm. Parámetros: dataset, modelos a evaluar y B.
- Validado ejecutando sus celdas como script (`notebooks/probar_notebook.py`) en India y Japón, con la muestra
  (base_s0 y kd_s0, 14 motores + 2 .pt) y B = 1 000: datos, huellas, mAP, consistencia, ECE de los 52 modelos,
  matrices de confusión y D, IC y p de Holm de las 10 hipótesis coinciden con los resultados oficiales
  (diferencia máxima 0.000005, redondeo a 5 decimales).
- Para abrirlo en Jupyter o VS Code, el venv de WSL necesita `ipykernel` (no está instalado).

## 2026-12-03 — Aplicación web, Fase 1 (`aplicacion_destilacion_yolo/`)

- Next.js 16.5 + Tailwind 4 + shadcn/ui (Base UI) + ONNX Runtime Web 1.31.1. Secciones: Resumen (resultados
  oficiales de ambos datasets), Galería (30 fotos de prueba con más aciertos, 15 por dataset), Cámara (tiempo real) y
  Modelos (descarga, caché y verificación SHA-256). Solo los 12 alumnos ONNX FP32; inferencia en el navegador.
- Datos generados con `aplicacion_destilacion_yolo/scripts/preparar_datos.py` desde runs/ y results/.
- Validación: el posprocesado de la app reproduce a Ultralytics con el mismo tensor (12 casos, Δ ≤ 0.24 px); de
  punta a punta en Edge, las 26 detecciones en 12 fotos coinciden con las oficiales de TensorRT (WASM ~80 ms,
  WebGPU ~10–30 ms por imagen); cámara simulada ~25 FPS. Corregido un cierre de pestaña por dos inferencias
  simultáneas sobre la misma sesión de WebGPU (cola por sesión).
- Pendiente (Fase 2): publicación en Vercel (los ONNX están excluidos por el .gitignore), licencia de las fotos y
  prueba en celular.

## 2026-12-04 — Aplicación web: cámara con modos Video y Fotografía; mAP en el selector

- `/camara` con dos modos: Video (el anterior; se reinicia solo al cambiar de modelo con la cámara encendida) y
  Fotografía (tomar foto con la cámara o subir imagen; detección única a confianza 0.05 y filtrado en pantalla con el
  deslizador, equivalente a detectar con cada umbral; descarga de la imagen anotada).
- El selector de modelo y las tarjetas de /modelos muestran mAP@0.5 y mAP@0.5:0.95 oficiales (TensorRT FP32, test).
- Probado en Edge (Playwright, cámara simulada): video ~28 FPS con WebGPU; foto subida 4 daños en ~10 ms, con
  umbral 0.60 quedan 3; foto tomada analizada; descarga anotada; sin errores en la consola.

## 2026-12-04 — Aplicación web: tema visual

- Paleta más técnica: base azul pizarra (oscuro por defecto), acento cian para acciones, navegación activa e
  indicadores; retícula sutil de fondo; cifras en Geist Mono; etiquetas de sección en mayúsculas monoespaciadas.
  Base y destilado conservan azul y naranja. Revisado en oscuro, claro y a 390 px.

## 2026-12-04 — Aplicación web: mejor semilla por tipo

- /modelos resalta la mejor semilla de cada tipo y dataset (mayor mAP@0.5 de prueba; desempate por mAP@0.5:0.95):
  India base s0 (0.327) y destilado s1 (0.322); Japón base s2 (0.518) y destilado s0 (0.524). También se marca en el
  selector de modelos, y la galería abre por defecto con el mejor destilado de India.

## 2026-12-04 — Umbral de confianza de operación por alumno (`notebooks/umbral_confianza.ipynb`)

- Elegido en VALIDACIÓN (predicciones FP32 de los 12 alumnos, protocolo D6 en val), con el emparejamiento del ECE y
  tres criterios fijados en `configs/umbral_confianza.yaml`: máximo F1 macro, máximo F2 macro (recomendado) y mayor
  recall de baches con precisión de baches ≥ 0.50. Estabilidad: meseta (±0.01) e IC 95 % por bootstrap (B = 200).
- Umbrales: F1 0.11–0.28 (cerca del 0.25 del estudio); F2 0.10–0.15; recall_D40 0.15–0.27.
- Prueba (una sola vez), media de los 6 alumnos: con el umbral F2 frente a 0.25, F2 macro 0.316 → 0.359 (India) y
  0.493 → 0.551 (Japón); recall de baches 0.343 → 0.473 y 0.506 → 0.613; precisión de baches 0.569 → 0.383 y
  0.640 → 0.461. El F2 mejora en los 12 alumnos.
- Salidas: `results/tables/umbral_confianza.csv`, `results/figures/umbral_confianza.png` y
  `aplicacion_destilacion_yolo/data/umbrales.json` (valor por defecto del deslizador de la cámara, por modelo).

## 2026-12-04 — Combinación confianza × NMS por alumno (parte B de `notebooks/umbral_confianza.ipynb`)

- Inferencia una vez por imagen (letterbox 640, FP32, una clase por caja) y NMS para cada valor de la rejilla
  (IoU 0.30–0.85, por clase y entre clases) × confianza 0.05–0.90; F2 macro en VALIDACIÓN; bootstrap B = 200.
  Control: con NMS 0.7 por clase reproduce la curva de la parte A (Δ F2 máx. 0.003).
- Par elegido: confianza 0.05–0.14 e IoU de NMS 0.35–0.65 (casi siempre 0.40–0.55), NMS entre clases en 10 de 12.
  La meseta de NMS es ancha (≈ 0.30–0.60): cualquier valor de ese rango rinde casi igual.
- Prueba (una vez), media de los 6 alumnos, estudio → solo confianza → confianza + NMS: F2 macro 0.316 → 0.359 →
  0.375 (India) y 0.493 → 0.552 → 0.578 (Japón); recall de baches 0.343 → 0.473 → 0.490 y 0.506 → 0.613 → 0.647;
  precisión de baches 0.570 → 0.384 → 0.409 y 0.641 → 0.461 → 0.472. Mejora el F2 en los 12 alumnos.
- Aplicación: Cámara (video y foto) con deslizadores de confianza e IoU de NMS e interruptor de NMS entre clases, con
  el par recomendado por modelo (`data/umbrales.json`); en foto, el NMS se reaplica sin volver a ejecutar el modelo.
  Las cajas se dibujan de menor a mayor confianza (la etiqueta más confiable queda encima). Probado en Edge.

## 2026-12-04 — Aplicación web movida a un repositorio aparte

- La aplicación (`aplicacion_destilacion_yolo/`) pasó a la carpeta hermana `../aplicacion_destilacion_yolo`, con su
  propio git (commit inicial `886ce53`) para publicarla en GitHub y desplegarla en Vercel. Incluye los 12 ONNX
  (~121 MB), que este repositorio excluye.
- Se borró de este repositorio. `scripts/preparar_datos.py` de la app lee este proyecto como carpeta hermana
  (`../Codigo`, o `--repo`); `configs/umbral_confianza.yaml` escribe ahora `../aplicacion_destilacion_yolo/data/umbrales.json`.

## 2026-12-09 — Paper: revisión de referencias (menos preprints, más Q1/Q2)

- Respaldo: `paper/main_antes_referencias_20261209.tex`, `paper/refs_antes_referencias_20261209.bib`,
  `paper/figures/prisma_flujo_antes_20261209.pdf`.
- Retiradas: nagel (white paper, arXiv), krishnamoorthi (white paper, arXiv), khanam (arXiv) y cong (sin DOI).
- Corregidas (eran ponencias revisadas citadas como arXiv): polino, mishra y micikevicius (ICLR 2018, verificadas en el
  índice oficial) y guo2017 (ICML 2017, PMLR 70). Se mantienen como preprints hinton (fundacional) y karjol (antecedente
  directo).
- Agregadas, verificadas en Crossref: arya2021 (Autom. Constr.), deng2020 (Proc. IEEE), liang2021 (Neurocomputing),
  nagel2019 (ICCV), li2019fqn (CVPR), sapkota2025 (Artif. Intell. Rev.), wang2022 (IEEE TPAMI), kim2025 (IEEE Access),
  silvafilho2023 (Mach. Learn.), kuppers2020 (CVPRW) y pham2020 (ASE). Total: 52 referencias.
- PRISMA: Cong et al. se excluyó en texto completo con el criterio nuevo E8 (fuente sin DOI verificable, añadido tras el
  cribado): 9 estudios incluidos. Diagrama regenerado con `python -m src.report.prisma_flujo` (`configs/prisma.yaml`).
- Contenido nuevo apoyado en las referencias: transferibilidad entre países (Arya), dificultad de cuantizar detectores
  (Li), calibración del maestro y eficacia de la destilación (Kim; con el ECE del maestro, Tabla V), ECE en detección
  como precisión por intervalo (Küppers), sensibilidad de MinMax a valores extremos (Gholami) y variabilidad entre
  entrenamientos (Pham). El contenido llega a la página 13 (límite 14).

## 2026-12-09 — Paper: revisión de Resultados, Discusión y Conclusiones

- Cada cifra se verificó contra metrics.csv, hypothesis_tests.csv, exploratory.csv, analisis_clases/,
  sensibilidad_calibracion.csv, efficiency(_reps).csv y activaciones_maestro_alumno.csv.
- Resultados: textos más cortos por tema. Tabla IV con columna de recall (punto de máximo F1). El maestro pasó a una
  subsección propia (V-E, sensibilidad del maestro). Se eliminó el análisis por clase (Tabla VII): lo ligado al OE2
  (recall de los baches con PTQ y QAT) pasó a V-B. Correcciones: OpenVINO del maestro medido en validación (0.331 →
  0.330), falsas alarmas 37–47 %, latencia de la cuantización explícita +16–17 % (no 15 %), variación entre semillas en
  Japón «0.010 frente a 0.002» (no «cinco veces»).
- Discusión: 8 temas sin referencias externas; limitaciones nuevas: sin datos públicos anotados de vías peruanas o
  latinoamericanas, y resultados ligados a la pila de hardware y software (solo el ONNX es portable).
- Conclusiones: respuesta a las preguntas, recomendaciones de despliegue y trabajo futuro (incluye datos peruanos).
- Bibliografía: 50 referencias (salieron cho y pham2020, que solo se citaban en la Discusión). Agradecimientos con la
  declaración de uso de IA (Claude, Anthropic), según la política de IEEE. Contenido hasta la página 12.

## 2026-12-09 — Paper: Apéndice E (ejemplos de detección en Japón)

- `python -m src.report.figura_detecciones --dataset japan` (WSL). El script ahora escribe las salidas de la réplica en
  `results/japan/` (configs/report.yaml, detecciones.por_dataset) y no sobrescribe las de India.
- Misma regla que India: semilla con la mAP@0.5 mediana en TRT FP32 (base s1, KD s1); imágenes por F1 medio de los 4
  modelos mostrados, entre las 343 imágenes de prueba con ≥ 3 cajas reales (F1 de 0 a 1, mediana 0.50, p10 0.127;
  26 con F1 = 0). Alta: Japan_002239 (1.00); media: Japan_001994 (0.50); baja: Japan_000920 (0.125).
- Figura `results/japan/figures/detecciones_paper.{png,pdf}` → `paper/figures/detecciones_paper_japon.pdf`; tabla
  `results/japan/tables/detecciones_seleccion.csv`. Apéndice D renombrado «Ejemplos de detección en India».

## 2026-12-09 — Paper: resumen reestructurado y consistencia del resto de secciones

- Resumen: ~245 palabras, en el orden contexto → brecha → objetivo → método → resultados (P1, P3, P4, P5) → hallazgo
  principal → recomendación.
- Verificados contra el repo: Tabla I (env_check.json, engines.csv), horas de GPU (compute_budget.csv), limpieza de
  datos (data_audit.csv), selección del maestro y piloto de λ (LOG), criterio del mejor punto de control (fitness de
  Ultralytics 8.4.164 = mAP@0.5:0.95), capas INT8 y control de consistencia.
- Corregido: frase incompleta de MSRD-DET (III-A); «clases minoritarias como los baches» → «clases poco
  representadas» (en India los baches son la clase mayoritaria); IV-E alineado con lo que se reporta (AP de los baches;
  precisión global y recall de los baches); el maestro solo se cuantizó con TensorRT (IV-D); V-C aclara que la
  subconfianza difiere de la sobreconfianza habitual en clasificación; RDD2022 «se liberó» en 2022.

## 2026-12-09 — Figuras: «KD» → «destilado»

- Revisadas las Fig. 2 (mAP según el método de cuantización) y 3 (bosque): sus valores coinciden con metrics.csv y
  hypothesis_tests.csv.
- Terminología unificada con el texto: eje de la Fig. 3 («favorece al destilado») y paneles de las figuras de los
  Apéndices D y E («Destilado s…»). Regeneradas con `python -m src.report.figuras_hipotesis` y
  `python -m src.report.figura_detecciones --dataset {india,japan}` (mismas semillas e imágenes) y copiadas a
  paper/figures; figuras de la app actualizadas con `preparar_datos.py --solo-ajuste`.

## 2026-12-09 — Limpieza de la carpeta `notebooks/`
- Se eliminaron los scripts que no son notebooks (`generar_notebook.py`, `generar_notebook_umbral.py`,
  `probar_notebook.py`) para que quien revise la carpeta solo vea los dos notebooks. Desde ahora los notebooks se
  editan directamente; los generadores quedan en el historial de git (último commit: `82ddcb1`).

## 2026-12-09 — README reescrito
- Nuevo orden: problemática y objetivos → estructura del proyecto → pipeline → metodología → consideraciones en cada
  etapa → hiperparámetros → resultados → conclusiones; luego entorno, notebooks, reproducibilidad, licencia y
  créditos. Resultados y conclusiones alineados con el paper revisado (P1–P5, recall de baches, umbral de operación).

## 2026-12-09 — Experimento aparte: YOLO con backbone ResNet-50 (`notebooks/resnet.ipynb`)
- Arquitectura `configs/resnet/yolo_resnet50.yaml`: ResNet-50 de torchvision (ImageNet) como backbone (layer2/3/4 →
  P3/P4/P5, con conv 1×1 a 256/512/512) + cuello y cabeza de YOLO11. 37.7 M de parámetros, 106 GFLOPs.
- Protocolo `configs/resnet/experimento.yaml`: hiperparámetros de D2 (paciencia 50, semilla 0, sin caché) y evaluación
  D6 en prueba; comparación con los YOLO11 de `metrics.csv`. No forma parte de las hipótesis del estudio.
- Prueba de humo en Windows (1 época, 10 % de train, India): el flujo completo corre. Para entrenar en Windows se
  copiaron las imágenes de train de India y Japón a `data/yolo/` (no versionado).
- 2026-12-09 (cambio, antes de entrenar): backbone ResNet-50 → **ResNet-18** por tamaño (`configs/resnet/yolo_resnet18.yaml`):
  layer2/3/4 (128/256/512 canales) → P3/P4/P5; cuello con los anchos de YOLO11s (128/256/512). 17.4 M de parámetros y
  42.6 GFLOPs (ResNet-50: 37.7 M / 106). Se borró `yolo_resnet50.yaml`.

## 2026-12-09 — Presentación final: resultados ceñidos al paper
- `presentacion_final.pptx`, sección 2 (Resultados): de 12 a 9 diapositivas (divisor + 8), solo con el contenido de la
  Sección V del paper y la numeración de sus tablas y figuras (Tablas IV–VII, Figs. 2–4). Se quitó lo que no está en el
  paper: la diapositiva «confianza ≈ IoU», el recall de baches de Japón, los conteos de detecciones, la fila de ECE de
  OpenVINO y el detalle de capas INT8 e imágenes compartidas por conjunto de calibración. Maestro y conjunto de
  calibración se unieron en una diapositiva; la Fig. 2 incluye el recall de baches de India.
- 2026-12-09 (cont.): sección 5 — leyenda de clases (D00–D40) en «AP@0.5 por clase»; umbral de la tabla de tipos de
  error (confianza ≥ 0.25, NMS IoU 0.70, acierto con IoU ≥ 0.5); se quitó «Recall por clase». Nueva sección 6 «Ajuste
  para la aplicación» (divisor + 5 diapositivas) con los datos y figuras del endpoint /ajuste de la aplicación
  (`data/ajuste.json`, `public/figuras/umbral_confianza*.png`): método, curvas por umbral, mapas confianza × NMS, par
  por alumno y resultados en prueba (gráficos nativos). 35 diapositivas.
- 2026-12-09 (cont.): `guion_presentacion_final.docx`, guion de exposición de las 35 diapositivas (tiempo por diapositiva
  y acumulado, texto a decir, datos de respaldo y preguntas probables); total 20:00 min.

## 2026-12-10 — Experimento ResNet-18 terminado y en la presentación final
- `notebooks/resnet.ipynb` (YOLO con backbone ResNet-18, semilla 0, parada temprana: 153 épocas en India y 127 en
  Japón; mejor época 103 y 77). Prueba, .pt FP32, protocolo D6 (`results/tables/resnet_resultados.csv`): India
  mAP@0.5 0.328 (maestro 0.329, base 0.310 ± 0.020), mAP@0.5:0.95 0.132, AP D40 0.461; Japón mAP@0.5 0.531 (maestro
  0.553, base 0.517 ± 0.002), mAP@0.5:0.95 0.235, AP D40 0.635. AP de baches más alto de los cuatro modelos en ambos.
  Una sola semilla y Ultralytics 8.4.227 (Windows): no comparable de forma confirmatoria; fuera del paper.
- `presentacion_final.pptx`: sección 7 con 2 diapositivas (topología y comparación); 37 diapositivas.
