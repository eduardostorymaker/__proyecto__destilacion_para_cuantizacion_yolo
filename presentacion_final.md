# Presentación final: material de apoyo

Material para la exposición final, centrada en los resultados, la discusión y las conclusiones del paper revisado.
El proceso completo está en [fundamentos_experimentales.md](fundamentos_experimentales.md) y los resultados principales
en [README.md](README.md).

Última actualización: 2026-12-09.

## Contenido

1. [El proyecto: el pipeline](#1-el-proyecto-el-pipeline)
2. [Resultados](#2-resultados)
   1. [Desempeño en FP32 (P1): la destilación no mejora al alumno de forma consistente](#21-desempeño-en-fp32-p1-la-destilación-no-mejora-al-alumno-de-forma-consistente)
   2. [Pérdida por cuantización (P2, P3): lo decisivo es el método, no la destilación](#22-pérdida-por-cuantización-p2-p3-lo-decisivo-es-el-método-no-la-destilación)
   3. [Calibración (P4): la destilación no la mejora](#23-calibración-p4-la-destilación-no-la-mejora)
   4. [Contrastes de hipótesis: ningún efecto se replica](#24-contrastes-de-hipótesis-ningún-efecto-se-replica)
   5. [Fragilidad del maestro (complementario)](#25-fragilidad-del-maestro-complementario)
   6. [Sensibilidad al conjunto de calibración (complementario)](#26-sensibilidad-al-conjunto-de-calibración-complementario)
   7. [Eficiencia (OE5)](#27-eficiencia-oe5)
3. [Discusión](#3-discusión)
   1. [La destilación no protege de la cuantización](#31-la-destilación-no-protege-de-la-cuantización)
   2. [Por qué aportó poco](#32-por-qué-aportó-poco)
   3. [Lo decisivo es el esquema de cuantización](#33-lo-decisivo-es-el-esquema-de-cuantización)
   4. [Qué significa en la práctica](#34-qué-significa-en-la-práctica)
   5. [Fragilidad del maestro](#35-fragilidad-del-maestro)
   6. [Calibración](#36-calibración)
   7. [La variabilidad pesa tanto como los efectos](#37-la-variabilidad-pesa-tanto-como-los-efectos)
   8. [Limitaciones (9)](#38-limitaciones-9)
4. [Conclusiones](#4-conclusiones)
   1. [Las tres conclusiones del paper](#41-las-tres-conclusiones-del-paper)
   2. [Preguntas probables y respuestas cortas](#42-preguntas-probables-y-respuestas-cortas)
5. [Navegando en la data](#5-navegando-en-la-data)
   1. [¿Cuántas fotos tiene cada clase? ¿Por qué no se trató el desbalance?](#51-cuántas-fotos-tiene-cada-clase-por-qué-no-se-trató-el-desbalance)
   2. [¿Cuánto saca el modelo en cada clase? (AP@0.5 por clase)](#52-cuánto-saca-el-modelo-en-cada-clase-ap05-por-clase)
   3. [Precisión, recall, macro-F1 y matriz de confusión](#53-precisión-recall-macro-f1-y-matriz-de-confusión)
   4. [¿Qué error cuesta más en este contexto y qué métrica es la más importante?](#54-qué-error-cuesta-más-en-este-contexto-y-qué-métrica-es-la-más-importante)


---

# 1. El proyecto: el pipeline

Para recordar de qué trata el proyecto antes de los resultados (de `presentacion_parcial.pptx`, actualizado con India y Japón).

**Mostrar:** `results/figures/pipeline.png` (Fig. 1 del paper). Idéntico en India y Japón.

| Bloque | Qué hace | Qué produce | A dónde va |
|---|---|---|---|
| **1 · Datos** | Limpieza, auditoría, partición y conjunto de calibración | 4 conjuntos (entren., valid., prueba, calibración) | 2, 3, 4, 6 |
| **2 · Entrenamiento** | Maestro YOLO11m (el 11l se descartó por la regla fijada); 3 alumnos base (solo L_det) y 3 destilados (L_det + λ·L_CWD, λ = 1.0); semillas 0–2, 300 épocas | **7 modelos FP32** | 3, 4 |
| **3 · Cuantización** | TensorRT (FP32, FP16, PTQ INT8 implícita), OpenVINO (FP32, INT8), ModelOpt (PTQ-MO y QAT) | **45 modelos** (33 GPU · 12 CPU), registrados con SHA-256 | 4, 6 |
| **4 · Evaluación** | Mismo protocolo en prueba: letterbox 640, batch 1, conf ≥ 0.001, NMS IoU 0.7 | **52 evaluaciones** (45 + 7 de control en PyTorch): mAP, AP de baches, P, R, ECE, ΔmAP | 5 |
| **5 · Estadística** | Bootstrap pareado, Holm, no inferioridad | Tabla de hipótesis H1–H5 y exploratorios | Resultados |
| **6 · Eficiencia** | Latencia, FPS y tamaño de los 45 modelos | Tabla de eficiencia | Resultados |

**Detalles que suelen preguntar:**
- **Piloto de λ:** {0.5, 1, 2}, semilla 0, 50 épocas; ganó λ = 1.0 en India y en Japón (mAP@0.5:0.95 de validación).
- **CWD:** softmax espacial por canal (τ = 1) + divergencia KL en P3, P4 y P5; los adaptadores 1×1 se descartan al
  exportar, así que ambos alumnos tienen la misma arquitectura y el mismo costo.
- **PTQ-MO** es el control de la QAT: mismo esquema y calibración, sin ajuste fino. Así se separa el efecto del
  **esquema** (PTQ implícita frente a PTQ-MO) del efecto del **ajuste fino** (PTQ-MO frente a QAT).
- **ΔmAP** siempre dentro del mismo motor: GPU = TensorRT FP32 − cuantizado; CPU = OpenVINO FP32 − OpenVINO INT8.
- **Cómputo total:** unas 115 h de GPU (56 India + 59 Japón).

---

# 2. Resultados

**Tema central de la exposición final** (secciones 2 a 4). Es el contenido de las Secciones V, VI y VII del paper tal como quedaron tras
la revisión del 2026-12-09. Cada cifra se verificó contra el repositorio (`results/metrics.csv`,
`results/japan/metrics.csv`, `hypothesis_tests.csv`, `exploratory.csv`, `sensibilidad_calibracion.csv`,
`efficiency.csv`, `activaciones_maestro_alumno.csv`). En el paper se dice «alumno destilado»; aquí, igual.

**Mensaje de toda la exposición en una frase:** la destilación no protegió al YOLO11n de la cuantización INT8; lo que
decidió cuánto se pierde fue el esquema de cuantización.

**Orden sugerido de la exposición:**

| # | Tema | Pregunta | Figura o tabla |
|---|---|---|---|
| 1 | Desempeño en FP32 | P1 | Tabla IV, Fig. 2 |
| 2 | Pérdida por cuantización | P2, P3 | Tabla V, Fig. 2 |
| 3 | Calibración | P4 | Tabla V |
| 4 | Contrastes de hipótesis | P1–P5 | Tabla VI, Fig. 3 |
| 5 | Fragilidad del maestro | (complementario) | Fig. 4 |
| 6 | Sensibilidad a la calibración | (complementario) | — |
| 7 | Eficiencia | OE5 | Tabla VII |
| 8 | Discusión | — | sección 3 |
| 9 | Conclusiones | — | sección 4 |

## 2.1 Desempeño en FP32 (P1): la destilación no mejora al alumno de forma consistente

**Mostrar:** Tabla IV y el punto FP32 de la Fig. 2
(`results/figures/map_vs_cuantizacion.png`, `results/japan/figures/map_vs_cuantizacion.png`).

| | India base | India destilado | Japón base | Japón destilado |
|---|---|---|---|---|
| mAP@0.5 | 0.310 ± 0.020 | 0.316 ± 0.005 | 0.517 ± 0.002 | 0.513 ± 0.010 |
| AP de los baches (D40) | 0.378 | 0.401 | 0.581 | 0.546 |
| Precisión / recall (máx. F1) | 0.375 / 0.335 | 0.373 / 0.329 | 0.556 / 0.510 | 0.562 / 0.510 |
| Maestro, mAP@0.5 | 0.329 | | 0.553 | |

- **Nivel:** India +0.006 (menos que la variación entre semillas del base); Japón −0.004. El signo cambia.
- **Estabilidad:** en India la destilación redujo la variación entre semillas (d.e. 0.005 frente a 0.020); en Japón la
  aumentó (0.010 frente a 0.002).
- **Baches:** +0.023 en India, −0.035 en Japón. También cambia de signo.
- **Precisión y recall:** casi iguales entre alumnos.
- **Maestro:** supera a los alumnos por poco en India (0.013 a 0.019) y el doble en Japón (0.036 a 0.040), y aun así la
  destilación no ayudó en Japón.

**Cómo explicarlo:** «Todo lo que en India parecía un beneficio de la destilación (más estabilidad, mejores baches) se
invirtió en Japón. Por eso no se puede dar por supuesto.»

---

## 2.2 Pérdida por cuantización (P2, P3): lo decisivo es el método, no la destilación

**Mostrar:** Fig. 2 (los dos paneles). **Ojo:** el eje Y no empieza en 0; las caídas son de 2 a 4 puntos.

Pérdida de mAP@0.5 (ΔmAP = FP32 − cuantizado, mismo motor; media de 3 semillas):

| Método | India base | India destilado | Japón base | Japón destilado |
|---|---|---|---|---|
| FP16 (TensorRT) | 0.003 | 0.000 | 0.000 | 0.001 |
| **PTQ implícita INT8 (TensorRT)** | **0.035** | **0.031** | **0.022** | **0.018** |
| PTQ-MO INT8 (ModelOpt, sin ajuste) | 0.006 | 0.013 | 0.006 | 0.009 |
| QAT INT8 (ModelOpt + 30 épocas) | 0.006 | 0.011 | 0.016 | 0.010 |
| OpenVINO INT8 (CPU) | 0.003 | −0.001 | 0.000 | −0.008 |

- **FP16** reduce la precisión sin pasar a enteros: prácticamente gratis.
- **La PTQ implícita de TensorRT** es la única que pierde claramente.
- **PTQ-MO recupera casi todo sin reentrenar**, y la QAT no mejora sobre ella (en Japón empeoró al base, y en
  validación su mejor punto llegó en la primera época en 4 de 6 corridas) → **la recuperación viene del esquema, no
  del ajuste fino**.
- **Destilado frente a base:** con PTQ pierde 0.004 menos en ambos datasets; tras cuantizar, en India queda 0.010 por
  encima del base (en Japón, 0.001).
- **Cómo se pierde (OE2, baches):** la PTQ implícita vuelve al modelo **más conservador**, no menos preciso. En India,
  el alumno base produjo un 20 % menos de detecciones con casi la misma precisión, y su recall de baches bajó de
  0.329 a 0.250: **deja de detectar 1 de cada 4 baches**. El destilado bajó de 0.356 a 0.310; la QAT lo recuperó en
  ambos (0.341 y 0.352). En Japón la cuantización casi no cambió el reparto de errores.

**Cómo explicarlo:** «Con los mismos pesos, cambiar de herramienta de cuantización reduce la pérdida de 3.5 a menos
de 1.3 puntos. Eso pesa mucho más que destilar.»

---

## 2.3 Calibración (P4): la destilación no la mejora

**Mostrar:** columnas de ECE de la Tabla V.

| ECE | India base | India destilado | Japón base | Japón destilado |
|---|---|---|---|---|
| FP32 | 0.088 | 0.098 | 0.139 | 0.139 |
| PTQ implícita | 0.096 | 0.113 | **0.109** | 0.134 |
| PTQ-MO | 0.110 | 0.112 | 0.158 | 0.148 |
| QAT | **0.077** | **0.085** | **0.088** | **0.086** |
| OpenVINO INT8 | 0.087 | 0.097 | 0.134 | 0.133 |

- **Subconfianza:** en FP32 los alumnos aciertan el 55 % (India) y el 61 % (Japón) de sus detecciones, con confianza
  media de 0.47–0.48. Es lo contrario de la sobreconfianza habitual en clasificación.
- **PTQ implícita:** empeora el ECE en India pero mejora el del base en Japón, y no parejo: dos semillas bajaron
  (0.143 → 0.079 y 0.153 → 0.091) y la tercera subió (0.122 → 0.157).
- **QAT:** el mejor ECE en ambos datasets, pero **sobre todo porque baja la tasa de acierto** hasta acercarla a la
  confianza (India 0.55 → 0.51; Japón 0.61 → 0.58), no tanto porque suba la confianza.
- **Variación entre semillas** del ECE (d.e. 0.01–0.07): del mismo orden que las diferencias entre alumnos.

### Material de respaldo: por qué los alumnos son subconfiados

En YOLO11 la confianza **no es una probabilidad de acierto**: se entrena con objetivos ponderados por el IoU, así que
funciona como una **estimación del IoU** de la caja. Comprobado con nuestras predicciones (alumno base, prueba,
3 semillas):

| Confianza de la caja | IoU real medio, India | IoU real medio, Japón |
|---|---|---|
| 0.25–0.35 | 0.44 | 0.44 |
| 0.45–0.55 | 0.58 | 0.59 |
| 0.65–0.75 | 0.66 | 0.71 |
| 0.75–1.00 | 0.73 | 0.79 |

Como una detección cuenta como acierto con IoU ≥ 0.5, una caja con IoU 0.6 es un acierto completo pero su confianza
ronda 0.6 → **acierto > confianza = subconfianza**. Tabla de fiabilidad (alumno base, FP32): las cajas con confianza
0.73–0.80 aciertan el 90 % (India) y el 92 % (Japón).

**Lectura del ECE:** 0.088 significa que, en promedio, la confianza mostrada se queda unos 9 puntos por debajo de la
tasa real de acierto.

---

## 2.4 Contrastes de hipótesis: ningún efecto se replica

**Mostrar:** Fig. 3 (bosque, `results/figures/presentacion_final/bosque_hipotesis.png`) y Tabla VI.

**Cómo leer la Fig. 3:** cada fila es una hipótesis (morado = India, verde = Japón); punto = diferencia observada,
barra = IC 95 % (H5: IC 90 %), circulitos = cada semilla; a la derecha de 0 favorece al destilado. En el panel de ECE,
D negativo = el destilado está peor calibrado.

| Pregunta | India | Japón |
|---|---|---|
| P1 · H1 (FP32) | +0.006, IC con 0 | −0.004, IC con 0 |
| P2 · H2a (PTQ) / H2b (QAT) | +0.010 (3/3 semillas) / +0.001 | +0.001 / +0.002 |
| P3 · H3a (PTQ) / H3b (QAT) | +0.004 (p Holm 1.000) / −0.005 | +0.004 (0.566) / +0.006 (0.388) |
| P4 · H4a (ECE PTQ) / H4b (QAT) | −0.016 / −0.008 | **−0.025 (p Holm 0.005\*)** / +0.003 |
| P5 · H5 (no inferioridad, δ = 0.010) | −0.019, IC 90 % [−0.033, −0.009] | −0.005, IC 90 % [−0.014, 0.004] |

- **Casi todas las barras cruzan el 0.** El único rechazo (H4a, Japón) va **en contra** de la destilación, con solo
  2 de 3 semillas, y se debe a que dos alumnos base mejoraron su ECE al cuantizar.
- **Identidad H2 = H1 + H3:** la ventaja del destilado tras la PTQ en India (0.010) = ventaja en FP32 (0.006) + pérdida
  algo menor (0.004). No es más robusto: ya partía algo mejor.
- **P5:** en India el base con QAT es claramente mejor que el destilado con PTQ → **la destilación no sustituye a la
  QAT**.
- **Sensibilidad:** las mismas conclusiones sin D10, con baches, con OpenVINO y con mAP@0.5:0.95; la única excepción es
  mAP@0.5:0.95 en Japón (el destilado pierde algo menos), pequeña y que no aparece en India.

---

## 2.5 Fragilidad del maestro (complementario)

**Mostrar:** Fig. 4 (`results/figures/activaciones_maestro_alumno.png`).

- Con la PTQ implícita el maestro **colapsa**: 0.329 → 0.151 (India) y 0.553 → 0.316 (Japón), entre 0.14 y 0.22 más
  que los alumnos. En India ninguna detección llega a 0.25; en Japón solo el 24 % es correcta.
- Con FP16 no pierde nada, y en validación con OpenVINO tampoco (0.331 → 0.330).
- **Causa — valores extremos en las activaciones de su cabeza:** en la peor capa, el máximo es 474 frente a un
  percentil 99.99 de 12.8 (cociente 37). La calibración MinMax fija la escala con el máximo: cada nivel de INT8 vale
  474/127 ≈ 3.7 y los valores normales quedan en 3–4 niveles. En el alumno el cociente no supera 2.4 (≈ 53 niveles
  útiles).
- **Cómo leer la Fig. 4:** eje X = posición de la convolución (0 entrada, 1 salida); eje Y (logarítmico) = máximo /
  p99.99; zona gris = cabeza de detección. Verde (maestro) se dispara solo en la cabeza; azul (alumno) siempre < 2.4.
- **Para preguntas:** son **activaciones** (valores que produce la red al procesar cada imagen), no pesos. No
  contaminan la destilación: el maestro destila sin cuantizar y CWD toma las características **antes** de la cabeza,
  donde el maestro es normal. Por qué el maestro desarrolló esos valores no se investigó (hipótesis: mayor capacidad y
  logits de la cabeza que la pérdida no penaliza).

---

## 2.6 Sensibilidad al conjunto de calibración (complementario)

India, semilla 0, recalibrada con otros dos conjuntos de 500 imágenes (semillas 43 y 44):

| Conjunto | 42 (original) | 43 | 44 |
|---|---|---|---|
| Pérdida PTQ, base | 0.039 | 0.040 | 0.032 |
| Pérdida PTQ, destilado | 0.024 | 0.029 | 0.031 |
| Diferencia base − destilado | 0.015 | 0.011 | **0.001** |
| ECE destilado con PTQ | 0.081 | 0.058 | 0.115 |

- La pérdida es estable (2.4 a 4.0 puntos), pero **la comparación entre alumnos cambia tanto como el efecto de la
  destilación**. El ECE es aún más sensible. Con OpenVINO la pérdida nunca superó 0.012.

---

## 2.7 Eficiencia (OE5)

**Mostrar:** Tabla VII (India; Japón solo como verificación, < 6 % de diferencia).

| | FP32 | INT8 | Ganancia |
|---|---|---|---|
| GPU (TensorRT) | 1.70 ms · 12.9 MB | 0.71 ms · 4.5 MB | 2.4× más rápido |
| CPU (OpenVINO) | 15.55 ms · 10.2 MB | 8.98 ms · 3.2 MB | 1.7× más rápido |

- Cuantización explícita (PTQ-MO, QAT): 0.82–0.83 ms, **16–17 % más lenta** que la implícita (unos 0.1 ms).
- Ambos alumnos cuestan lo mismo; el maestro acelera 4.5× con INT8.
- Con INT8 en GPU el **preprocesado (0.86 ms) ya supera a la inferencia** (0.71 ms).

---

# 3. Discusión

Ocho temas, como en la Sección VI del paper: una discusión sobre nuestros propios resultados, sin comparaciones con otros trabajos.

## 3.1 La destilación no protege de la cuantización

Pierde solo 0.004 menos con PTQ, sin significancia; su única
ventaja tras cuantizar ya existía en FP32; sus beneficios de India se invierten en Japón.

## 3.2 Por qué aportó poco

El alumno no tenía valores extremos (2.4) → poco que corregir; CWD transfiere la
distribución espacial de las características, no su escala; la brecha con el maestro no lo explica (doble en Japón
sin mejor resultado) y el maestro tampoco estaba mejor calibrado (ECE 0.097 frente a 0.088 en India; 0.166 frente a
0.139 en Japón).

## 3.3 Lo decisivo es el esquema de cuantización

PTQ implícita 1.8–3.5 puntos; OpenVINO y PTQ-MO ≤ 1.3. La pérdida
depende de la herramienta, no de INT8. Costo: +16–17 % de latencia (0.1 ms).

## 3.4 Qué significa en la práctica

La PTQ deja de detectar 1 de cada 4 baches en India; en inspección vial un daño no
detectado no se repara → vigilar el recall de los baches, no solo la mAP.

## 3.5 Fragilidad del maestro

No depende del tamaño sino de las activaciones y del calibrador → verificar la PTQ de
cada modelo (por ejemplo, el cociente máximo / p99.99).

## 3.6 Calibración

La destilación no la mejora; la PTQ la altera de forma impredecible; la QAT la mejora sobre todo
bajando el acierto → el umbral de confianza de FP32 no se transfiere a INT8.

## 3.7 La variabilidad pesa tanto como los efectos

H1 India de −0.013 a +0.025 según la semilla; el calibrador mueve la
diferencia de pérdida de 0.015 a 0.001 → con una sola corrida se podría concluir cualquier cosa.

## 3.8 Limitaciones (9)

1. La ventaja del maestro sobre los alumnos es pequeña, sobre todo en India, y el YOLO11l no superó al YOLO11m.
2. La variación entre semillas del alumno base en India (unos 2 puntos) supera el margen de no inferioridad de H5.
3. La PTQ implícita usa la configuración por defecto del exportador, y la sensibilidad al calibrador solo se evaluó en
   India y en una semilla.
4. La QAT se aplicó sin destilación y solo en GPU.
5. D10 de India tiene solo 9 instancias de prueba.
6. El bootstrap sobre imágenes no captura la variación entre semillas ni la del calibrador.
7. En India, el análisis estadístico y las hipótesis exploratorias se fijaron después de ver los resultados
   descriptivos; solo Japón las pone a prueba.
8. **No hay un dataset público y anotado de vías peruanas o latinoamericanas** (RDD2022 no incluye Latinoamérica): los
   resultados no se trasladan directamente a ese contexto.
9. **Los resultados dependen de la pila de hardware y software:** en otro equipo solo el ONNX es portable, y su versión
   cuantizada debe reconstruirse y verificarse de nuevo.

Además, se usaron una sola familia de modelos y un solo método de destilación.

---

# 4. Conclusiones

## 4.1 Las tres conclusiones del paper

1. **Respuesta a las preguntas:** la destilación no mejoró al alumno en FP32 (P1) ni lo dejó claramente por encima del
   base tras cuantizar (P2); no redujo la pérdida por cuantización (P3: 0.004 menos con PTQ, sin significancia); no
   mejoró la calibración (P4; el único resultado significativo fue en contra); y el destilado con PTQ no alcanzó al
   base con QAT (P5). Ningún efecto se replicó entre India y Japón.
2. **Recomendaciones para el despliegue:** el esquema de cuantización es lo decisivo (ModelOpt redujo la pérdida de
   1.8–3.5 a 0.6–1.6 puntos). Usar ModelOpt en GPU (+16–17 % de latencia) y OpenVINO en CPU (1.7× más rápido sin
   pérdida relevante); verificar la PTQ de cada modelo; vigilar el recall de los baches; ajustar el umbral de
   confianza sobre el modelo cuantizado; comparar métodos con varias semillas.
3. **Trabajo futuro:** destilar durante la QAT; otros métodos de destilación y maestros con mayor ventaja; variar el
   calibrador en todos los modelos; otros países de RDD2022 y datos de vías latinoamericanas, en particular peruanas.

## 4.2 Preguntas probables y respuestas cortas

- **«Si la destilación no sirvió, ¿para qué el estudio?»** Para responder con evidencia una pregunta abierta: en este
  dominio nadie había comparado detectores destilados y no destilados tras cuantizar. Un resultado negativo bien medido
  (2 datasets, 3 semillas, estadística preespecificada, PTQ y QAT) evita que otros asuman un beneficio que no existe.
- **«¿Por qué la QAT no ganó a PTQ-MO?»** Porque lo que recupera la precisión es el esquema de cuantización explícito,
  que ambas comparten; el ajuste fino aportó poco y en Japón su mejor punto llegó en la primera época.
- **«¿El único resultado significativo no contradice todo?»** Es H4a en Japón, en contra de la destilación, con 2 de 3
  semillas y causado por la mejora del base; además el ECE cambia mucho con el calibrador. Se reporta con cautela.
- **«¿Los valores extremos del maestro afectan a los alumnos?»** No: la destilación usa al maestro sin cuantizar y CWD
  toma las características antes de la cabeza, donde el maestro es normal.
- **«¿Sirve para Perú?»** No directamente: RDD2022 no tiene datos latinoamericanos. Es la limitación octava y parte del
  trabajo futuro.
- **«¿Qué recomendarían a quien despliegue un detector ligero?»** Elegir bien la herramienta de cuantización
  (ModelOpt u OpenVINO), verificar el modelo cuantizado (mAP, recall de baches, activaciones) y ajustar el umbral sobre
  el modelo desplegado.

---

# 5. Navegando en la data

> **Nota (2026-12-09):** el análisis por clase de esta sección (AP por clase, matrices de confusión, tipos de error) ya
> no está en el paper; allí solo quedó el recall de los baches (Sección V-B). Se conserva aquí como respaldo para preguntas.

**Origen de los datos de esta sección:** `python -m src.report.analisis_clases` (configuración
`configs/analisis_clases.yaml`). No vuelve a correr ningún modelo: usa las predicciones de test ya guardadas (las
mismas de la mAP y el ECE). Tablas en `results/tables/analisis_clases/` (India) y
`results/japan/tables/analisis_clases/` (Japón); figuras en `results/figures/presentacion_final/`. Es un análisis
descriptivo hecho después de ver test (registrado en `protocol_deviations.csv`); no cambia las hipótesis.

---

## 5.1 ¿Cuántas fotos tiene cada clase? ¿Por qué no se trató el desbalance?

![Distribución de clases](results/figures/presentacion_final/distribucion_clases.png)

| Clase | India: imágenes | India: instancias | % | En test | Japón: imágenes | Japón: instancias | % | En test |
|---|---|---|---|---|---|---|---|---|
| D00 grieta longitudinal | 1 109 | 1 555 | 23 % | 227 | 2 797 | 4 049 | 25 % | 605 |
| D10 grieta transversal | 60 | 68 | **1 %** | **9** | 2 240 | 3 979 | 24 % | 591 |
| D20 piel de cocodrilo | 1 758 | 2 021 | 30 % | 300 | 4 714 | 6 198 | **38 %** | 925 |
| D40 bache | 1 530 | 3 187 | **47 %** | 464 | 1 390 | 2 243 | 14 % | 361 |
| Fondo (sin daños) | 4 483 imágenes (58 %) | | | | 2 606 imágenes (25 %) | | | |

Una imagen puede tener varias clases, por eso las imágenes por clase no suman el total.

- **India está muy desbalanceada:** D40 tiene 47 veces más instancias que D10.
- **Japón está casi balanceado:** la razón entre la clase mayoritaria (D20) y la minoritaria (D40) es 2.8.

#### Por qué no se trató el desbalance

1. **El objetivo no es maximizar la mAP, sino comparar base frente a KD en condiciones idénticas.** Los dos alumnos ven
   exactamente los mismos datos, así que el desbalance los afecta por igual. Todas las hipótesis son diferencias
   pareadas (KD − base, misma semilla): lo que el desbalance le hace a uno se lo hace al otro.
2. **La métrica principal ya trata a las clases por igual.** La mAP es el promedio de la AP de cada clase (promedio
   macro): D10 pesa lo mismo que D40, aunque tenga 47 veces menos instancias. La clase mayoritaria no domina la
   métrica.
3. **Rebalancear sería otro tratamiento, con su propio efecto.** Sobremuestrear, reponderar la pérdida o usar focal
   loss cambia la receta por defecto de Ultralytics que fija el diseño (D2) y agrega hiperparámetros. Además, en
   detección el rebalanceo es problemático: las imágenes tienen varias clases a la vez, y sobremuestrear una imagen
   con D10 también duplica sus D00, D20 y D40.
4. **El desbalance refleja la frecuencia real de los daños** en las vías de cada país, y el test conserva la misma
   distribución (partición estratificada). Evaluar con la distribución real es lo que interesa en la práctica.
5. **D10 en India no tiene arreglo con técnicas de datos:** 68 instancias no contienen información suficiente.
   Se trata en el análisis, con la mAP sin D10 como sensibilidad.
6. **Japón funciona como control natural:** es un dataset casi balanceado y las conclusiones sobre la KD son las
   mismas (no mejora en FP32 ni reduce la pérdida por cuantización). Por tanto, el desbalance de India no es lo que
   produce esas conclusiones.

**Limitación que se reconoce:** el desempeño absoluto en las clases minoritarias de India (D10) es bajo, y tratar el
desbalance podría mejorarlo. Queda como trabajo futuro; no cambia la comparación entre alumnos.

---

## 5.2 ¿Cuánto saca el modelo en cada clase? (AP@0.5 por clase)

TensorRT, test, media de 3 semillas (el maestro tiene una corrida).

![AP por clase, India](results/figures/presentacion_final/ap_por_clase_india.png)
![AP por clase, Japón](results/figures/presentacion_final/ap_por_clase_japan.png)

**India**

| Clase | Maestro FP32 | Base FP32 | KD FP32 | Base PTQ | KD PTQ | Base QAT | KD QAT |
|---|---|---|---|---|---|---|---|
| D00 | 0.310 | 0.274 | 0.289 | 0.236 | 0.267 | 0.269 | 0.260 |
| D10 | 0.008 | 0.014 | 0.003 | 0.011 | 0.002 | 0.016 | 0.003 |
| D20 | 0.585 | 0.574 | 0.571 | 0.531 | 0.517 | 0.560 | 0.576 |
| D40 (mayoritaria) | 0.413 | 0.378 | 0.401 | 0.323 | 0.354 | 0.371 | 0.381 |

**Japón**

| Clase | Maestro FP32 | Base FP32 | KD FP32 | Base PTQ | KD PTQ | Base QAT | KD QAT |
|---|---|---|---|---|---|---|---|
| D00 | 0.447 | 0.426 | 0.434 | 0.413 | 0.433 | 0.417 | 0.436 |
| D10 | 0.444 | 0.394 | 0.399 | 0.355 | 0.377 | 0.367 | 0.386 |
| D20 (mayoritaria) | 0.697 | 0.666 | 0.674 | 0.640 | 0.641 | 0.649 | 0.649 |
| D40 | 0.622 | 0.581 | 0.546 | 0.572 | 0.531 | 0.569 | 0.540 |

**Pérdida por PTQ INT8 por clase** (AP@0.5 FP32 − INT8, media de 3 semillas):

| Clase | India base | India KD | Japón base | Japón KD |
|---|---|---|---|---|
| D00 | 0.039 | 0.022 | 0.014 | 0.001 |
| D10 | 0.003 | 0.002 | 0.039 | 0.022 |
| D20 | 0.043 | 0.055 | 0.026 | 0.033 |
| D40 | **0.056** | 0.047 | 0.009 | 0.015 |

**Lectura:**

- **La clase con más datos no es la mejor detectada en India.** D40 es la mayoritaria (47 %), pero la mejor AP es la de
  D20 (0.57); el bache tiene AP de 0.38–0.40. Los baches varían mucho en forma, tamaño y contraste. En Japón la
  mayoritaria, D20, sí es la mejor (0.67).
- **D10 en India es prácticamente indetectable** (AP ≈ 0.01, 9 instancias en test). Por eso la mAP de 4 clases de India
  queda baja y existe la sensibilidad sin D10.
- **La cuantización PTQ de TensorRT golpea más a la clase más importante de India:** el bache pierde 0.056 en el
  alumno base y 0.047 en el KD. La QAT recupera casi todo (pérdida de 0.007 y 0.020).
- **La KD ayuda en D40 en India y perjudica en D40 en Japón:** +0.023 en FP32 y +0.031 con PTQ en India; −0.035 en FP32
  y −0.041 con PTQ en Japón. El efecto de la KD por clase no es consistente entre datasets.
- **El maestro es mejor en casi todas las clases**, pero por poco en India (1–4 puntos) y algo más en Japón (2–5).

---

## 5.3 Precisión, recall, macro-F1 y matriz de confusión

**Punto de operación:** confianza ≥ 0.25 e IoU ≥ 0.5, el mismo del ECE. Cada detección, de mayor a menor confianza, se
empareja con la caja real libre de mayor IoU. La diagonal de cada matriz reproduce exactamente los aciertos usados en
el ECE (verificado en los 38 modelos).

**Cómo leer la matriz:** filas = clase real, columnas = clase predicha.
- Diagonal: aciertos.
- Fuera de la diagonal: el daño se detectó, pero con la clase equivocada.
- Columna **Fondo**: daño real no detectado (falso negativo).
- Fila **Fondo**: detección sin daño real (falsa alarma, falso positivo).

Por clase: precisión = TP / (TP + FP), recall = TP / (TP + FN), F1 = media armónica. **Macro** = promedio simple de
las 4 clases.

![Matriz de confusión, India](results/figures/presentacion_final/confusion_india.png)
![Matriz de confusión, Japón](results/figures/presentacion_final/confusion_japan.png)
![Precisión, recall y F1 por clase, India](results/figures/presentacion_final/prf_por_clase_india.png)
![Precisión, recall y F1 por clase, Japón](results/figures/presentacion_final/prf_por_clase_japan.png)

#### Macro P, R y F1 (media de 3 semillas)

| Dataset | Modelo | Macro P | Macro R | Macro-F1 | Macro-F1 sin D10 |
|---|---|---|---|---|---|
| India | Maestro FP32 | 0.405 | 0.317 | 0.352 | 0.469 |
| India | Base FP32 | 0.465 | 0.303 | 0.341 | 0.438 |
| India | KD FP32 | 0.402 | 0.306 | 0.338 | 0.451 |
| India | Base PTQ INT8 | 0.448 | **0.240** | 0.290 | 0.386 |
| India | KD PTQ INT8 | 0.413 | **0.261** | 0.312 | 0.415 |
| India | Base QAT INT8 | 0.385 | 0.312 | 0.338 | 0.436 |
| India | KD QAT INT8 | 0.375 | 0.314 | 0.333 | 0.444 |
| Japón | Maestro FP32 | 0.624 | 0.486 | 0.544 | 0.580 |
| Japón | Base FP32 | 0.604 | 0.466 | 0.523 | 0.558 |
| Japón | KD FP32 | 0.600 | 0.480 | 0.530 | 0.562 |
| Japón | Base PTQ INT8 | 0.578 | 0.468 | 0.511 | 0.548 |
| Japón | KD PTQ INT8 | 0.596 | 0.458 | 0.513 | 0.546 |
| Japón | Base QAT INT8 | 0.577 | 0.470 | 0.515 | 0.553 |
| Japón | KD QAT INT8 | 0.577 | 0.486 | 0.526 | 0.556 |

En India, la macro-P de 4 clases es inestable por D10: con 9 instancias en test y casi ninguna detección, su precisión
es 0 en unas semillas y alta en otras (una sola detección correcta basta). La versión sin D10 es más representativa.

#### Recall por clase (la métrica del error más costoso, ver 5.4)

| Clase | India base FP32 → PTQ → QAT | India KD FP32 → PTQ → QAT | Japón base FP32 → PTQ → QAT | Japón KD FP32 → PTQ → QAT |
|---|---|---|---|---|
| D00 | 0.248 → 0.189 → 0.275 | 0.264 → 0.242 → 0.280 | 0.403 → 0.393 → 0.402 | 0.414 → 0.410 → 0.426 |
| D10 | 0.037 → 0.000 → 0.037 | 0.000 → 0.000 → 0.000 | 0.336 → 0.349 → 0.340 | 0.358 → 0.351 → 0.382 |
| D20 | 0.597 → 0.520 → 0.597 | 0.604 → 0.491 → 0.622 | 0.626 → 0.616 → 0.629 | 0.636 → 0.589 → 0.636 |
| D40 | **0.329 → 0.250 → 0.341** | **0.356 → 0.310 → 0.352** | 0.499 → 0.513 → 0.509 | 0.512 → 0.482 → 0.501 |

#### Tipos de error (suma de 3 semillas, % de las cajas reales o de las detecciones)

| Dataset | Modelo | Aciertos | No detectados | Clase equivocada | Falsas alarmas (% de detecciones) |
|---|---|---|---|---|---|
| India | Base FP32 | 38.8 % | 60.0 % | 1.1 % | 43.9 % |
| India | Base PTQ INT8 | 31.5 % | **67.5 %** | 1.0 % | 42.8 % |
| India | Base QAT INT8 | 40.0 % | 58.4 % | 1.7 % | 47.0 % |
| India | KD FP32 | 40.7 % | 57.8 % | 1.6 % | 43.4 % |
| India | KD PTQ INT8 | 34.6 % | 64.3 % | 1.0 % | 43.4 % |
| India | KD QAT INT8 | 41.4 % | 57.0 % | 1.6 % | 47.1 % |
| Japón | Base FP32 | 48.4 % | 50.2 % | 1.4 % | 36.9 % |
| Japón | Base PTQ INT8 | 48.3 % | 50.4 % | 1.3 % | 40.3 % |
| Japón | Base QAT INT8 | 48.7 % | 49.7 % | 1.5 % | 39.8 % |
| Japón | KD FP32 | 49.8 % | 48.7 % | 1.5 % | 36.8 % |
| Japón | KD PTQ INT8 | 47.3 % | 51.1 % | 1.5 % | 37.9 % |
| Japón | KD QAT INT8 | 50.5 % | 47.9 % | 1.6 % | 39.6 % |

**Lectura:**

- **El error dominante es no detectar, no confundir clases.** Entre el 48 y el 68 % de los daños reales no se detectan
  a confianza 0.25, mientras que solo 1–2 % se detectan con la clase equivocada. El modelo distingue bien qué tipo de
  daño es; lo difícil es encontrarlo.
- **La PTQ de TensorRT en India vuelve al modelo más conservador:** genera menos detecciones (2 138 → 1 703 en el
  alumno base), la precisión casi no cambia y el recall cae (macro 0.303 → 0.240). Los daños no detectados suben de
  60 % a 67.5 %. Esto explica la caída de mAP: **la cuantización pierde recall, no precisión**.
- **La QAT recupera el recall** en India (macro 0.312–0.314), a costa de algunas falsas alarmas más (47 %).
- **En Japón la cuantización casi no cambia el reparto de errores** (±1–3 puntos).
- **KD frente a base:** la KD tiene un poco más de recall y de macro-F1 en casi todos los casos (India PTQ: macro-F1
  0.312 frente a 0.290; Japón QAT: 0.526 frente a 0.515), pero son diferencias de 1–2 puntos, del orden de la
  variación entre semillas.

**Dos advertencias al interpretar:**
- Un "no detectado" incluye detecciones mal localizadas (IoU < 0.5), no solo daños que el modelo no vio.
- Una "falsa alarma" puede ser un daño real que no estaba anotado: las anotaciones de RDD2022 no son exhaustivas, y en
  India el 58 % de las imágenes figura como fondo.

---

## 5.4 ¿Qué error cuesta más en este contexto y qué métrica es la más importante?

**El error más costoso es el falso negativo: un daño real que el sistema no detecta**, sobre todo un bache (D40).

- **Un falso negativo no se corrige después.** Si el sistema no reporta un bache, nadie lo revisa ni lo repara, y el
  daño sigue creciendo. Un bache sin reparar es un riesgo directo de accidentes y de daños a vehículos, y su
  reparación se encarece con el tiempo.
- **Un falso positivo sí se corrige barato.** En un sistema de inspección vial, las detecciones las revisa una
  persona o un segundo paso antes de enviar una cuadrilla. Una falsa alarma cuesta unos segundos de revisión.
- **Las clases no cuestan lo mismo:**
  - D40 (bache) es el más urgente: riesgo inmediato para la seguridad.
  - D20 (piel de cocodrilo) indica falla estructural del pavimento, precursora de baches.
  - D00 y D10 (grietas) son daños tempranos: importa detectarlas, pero su urgencia es menor.

**Métrica más importante según el propósito:**

| Propósito | Métrica | Por qué |
|---|---|---|
| Comparar modelos (lo que hace el paper) | **mAP@0.5** (y AP@0.5 de D40) | No depende de un umbral de confianza: resume todo el compromiso precisión-recall. Es la métrica estándar y la que usan las hipótesis |
| Desplegar el sistema | **Recall**, en especial el de **D40**, en el umbral de operación | Mide directamente el error más costoso. El umbral se elige para alcanzar un recall objetivo y se acepta la precisión que resulte |
| Resumen único que priorice el recall | F2 (pondera el recall 4 veces más que la precisión) | Alternativa al F1, que pesa igual ambos errores |

**Qué dicen nuestros datos desde esta perspectiva:**

- **La PTQ implícita de TensorRT aumenta justo el error más costoso en India:** el recall de D40 del alumno base baja de
  0.329 a 0.250 (−24 % relativo); el del alumno KD, de 0.356 a 0.310 (−13 %). En un sistema real, se pierde
  aproximadamente 1 de cada 4 baches que el modelo FP32 sí detectaba.
- **La QAT conserva el recall de D40** (0.341 y 0.352). Para un despliegue en INT8 en GPU, la QAT (o la PTQ con
  ModelOpt) es la opción segura.
- **La KD amortigua algo la pérdida de recall en D40 con PTQ en India** (pierde 0.046 frente a 0.079 del base), pero
  no en Japón, y la diferencia entre alumnos no fue significativa en las hipótesis (H3a).
- **En Japón ningún método cambia el recall de D40 de forma apreciable** (0.48–0.51).
