# Presentación final: material de apoyo

Documento de trabajo con los análisis y argumentos para la explicación final. Se va ampliando a medida que se
discute cada tema. El proceso completo está en [fundamentos_experimentales.md](fundamentos_experimentales.md) y los
resultados principales en [README.md](README.md).

Última actualización: 2026-11-27.

## Contenido

1. [Dataset](#1-dataset)
   1. [Fotos por clase y desbalance](#11-cuántas-fotos-tiene-cada-clase-por-qué-no-se-trató-el-desbalance)
   2. [AP por clase](#12-cuánto-saca-el-modelo-en-cada-clase-ap05-por-clase)
   3. [Precisión, recall, macro-F1 y matriz de confusión](#13-precisión-recall-macro-f1-y-matriz-de-confusión)
   4. [Error más costoso y métrica más importante](#14-qué-error-cuesta-más-en-este-contexto-y-qué-métrica-es-la-más-importante)
2. [Hipótesis](#2-hipótesis)
   1. [Cómo se contrastan](#21-cómo-se-contrastan)
   2. [Resultados y conclusiones por hipótesis](#22-resultados-y-conclusiones-por-hipótesis)
   3. [Gráficas](#23-gráficas)
   4. [Conclusión general](#24-conclusión-general)

---

# 1. Dataset

**Origen de los datos de esta sección:** `python -m src.report.analisis_clases` (configuración
`configs/analisis_clases.yaml`). No vuelve a correr ningún modelo: usa las predicciones de test ya guardadas (las
mismas de la mAP y el ECE). Tablas en `results/tables/analisis_clases/` (India) y
`results/japan/tables/analisis_clases/` (Japón); figuras en `results/figures/presentacion_final/`. Es un análisis
descriptivo hecho después de ver test (registrado en `protocol_deviations.csv`); no cambia las hipótesis.

---

## 1.1 ¿Cuántas fotos tiene cada clase? ¿Por qué no se trató el desbalance?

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

## 1.2 ¿Cuánto saca el modelo en cada clase? (AP@0.5 por clase)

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

## 1.3 Precisión, recall, macro-F1 y matriz de confusión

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

#### Recall por clase (la métrica del error más costoso, ver 1.4)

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

## 1.4 ¿Qué error cuesta más en este contexto y qué métrica es la más importante?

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

---

# 2. Hipótesis

**Origen de los datos de esta sección:** Fase 7 (India) y J7 (Japón), `python -m src.eval.bootstrap`; tablas
`results/tables/hypothesis_tests.csv` y `results/japan/tables/hypothesis_tests.csv`. Gráficas con
`python -m src.report.figuras_hipotesis` (configuración `configs/figuras_hipotesis.yaml`), en
`results/figures/presentacion_final/`. El plan estadístico se fijó antes de ver test (D7).

## 2.1 Cómo se contrastan

- **Estadístico D:** diferencia entre el alumno destilado (KD) y el alumno base. **D > 0 favorece siempre a la KD.** Se
  calcula por semilla (base_s frente a KD_s, s = 0, 1, 2) y se promedia.
- **mAP:** mAP@0.5 de 4 clases en test, dentro de TensorRT. **Pérdida** = mAP FP32 − mAP INT8.
- **ECE:** error de calibración (confianza ≥ 0.25, IoU ≥ 0.5, 15 intervalos); menor es mejor. **ΔECE** = ECE INT8 −
  ECE FP32.
- **Incertidumbre:** bootstrap pareado, 1 000 remuestreos de las imágenes de test con los mismos índices para todos los
  modelos. IC 95 % (H5: IC 90 %).
- **Confirmatorias (C):** H3a, H3b, H4a, H4b y H5, fijadas antes de ver test. Valor p bootstrap con corrección de Holm
  sobre las 5, por separado en cada dataset; se rechaza H0 si p de Holm < 0.05.
- **Exploratorias (E):** H1, H2a, H2b, H4c y H4d. Solo IC 95 % y signos por semilla, sin valor p.
- **Relación entre preguntas:** H2 = H1 + H3. La ventaja del KD cuantizado es su ventaja en FP32 más su menor pérdida.

| P | Pregunta | Hipótesis | Estadístico D | Tipo |
|---|---|---|---|---|
| P1 | ¿La KD mejora al alumno en FP32? | H1 | mAP KD − mAP base, FP32 | E |
| P2 | ¿El alumno KD cuantizado supera al base cuantizado con el mismo método? | H2a | mAP KD − mAP base, PTQ INT8 | E |
| | | H2b | mAP KD − mAP base, QAT INT8 | E |
| P3 | ¿La KD reduce la pérdida de mAP por cuantización? | H3a | pérdida base − pérdida KD, PTQ INT8 | C |
| | | H3b | pérdida base − pérdida KD, QAT INT8 | C |
| P4 | ¿El alumno KD cuantizado está mejor calibrado y su calibración se deteriora menos? | H4a | ECE base − ECE KD, PTQ INT8 | C |
| | | H4b | ECE base − ECE KD, QAT INT8 | C |
| | | H4c | ΔECE base − ΔECE KD, PTQ INT8 | E |
| | | H4d | ΔECE base − ΔECE KD, QAT INT8 | E |
| P5 | ¿Un alumno KD con PTQ alcanza a un alumno base con QAT? | H5 | mAP (KD + PTQ) − mAP (base + QAT); no inferioridad con δ = 0.010 | C |

## 2.2 Resultados y conclusiones por hipótesis

"Semillas a favor" cuenta en cuántas de las 3 semillas D > 0 (en H5, D > −δ). "Rep." indica si el resultado se
replica en los dos datasets (significativo, o IC sin el 0, y con el mismo signo).

### P1 · H1 (E): ¿La KD mejora al alumno en FP32?

| Dataset | D | IC 95 % | D por semilla (s0 / s1 / s2) | Semillas a favor |
|---|---|---|---|---|
| India | +0.006 | [−0.014, +0.016] | −0.013 / +0.006 / +0.025 | 2/3 |
| Japón | −0.004 | [−0.013, +0.007] | +0.010 / −0.010 / −0.011 | 1/3 |

- **India:** ventaja leve a favor de la KD, no concluyente. El IC incluye el 0 y una semilla va en contra.
- **Japón:** ligera desventaja de la KD, tampoco concluyente.
- **Conclusión:** **la KD no mejora al alumno en FP32 de forma consistente.** El signo cambia entre datasets y entre
  semillas. La variación entre semillas (hasta 0.038 en India) es mayor que el propio efecto. Rep.: no.

### P2 · H2a y H2b (E): ¿El alumno KD cuantizado supera al base cuantizado?

| Hipótesis | Dataset | D | IC 95 % | D por semilla | Semillas a favor |
|---|---|---|---|---|---|
| H2a (PTQ) | India | +0.010 | [−0.007, +0.019] | +0.001 / +0.010 / +0.018 | 3/3 |
| H2a (PTQ) | Japón | +0.001 | [−0.010, +0.011] | +0.003 / −0.000 / −0.001 | 1/3 |
| H2b (QAT) | India | +0.001 | [−0.015, +0.013] | −0.015 / −0.006 / +0.024 | 1/3 |
| H2b (QAT) | Japón | +0.002 | [−0.007, +0.013] | +0.015 / −0.008 / +0.000 | 2/3 |

- **India, PTQ:** es el resultado más favorable a la KD: el alumno KD cuantizado supera al base en las 3 semillas
  (+0.010). Pero el IC incluye el 0, y la ventaja viene sobre todo de su ventaja en FP32 (H1 = +0.006), no de que
  pierda menos (H3a = +0.004).
- **India, QAT:** sin diferencia (+0.001).
- **Japón:** sin diferencia ni con PTQ ni con QAT.
- **Conclusión:** **un alumno KD cuantizado no es claramente mejor que uno base cuantizado con el mismo método.** Hay
  una tendencia en India con PTQ que no se repite en Japón. Rep.: no.

### P3 · H3a y H3b (C): ¿La KD reduce la pérdida de mAP por cuantización?

| Hipótesis | Dataset | D | IC 95 % | p crudo | p Holm | D por semilla | Semillas a favor | Decisión |
|---|---|---|---|---|---|---|---|---|
| H3a (PTQ) | India | +0.004 | [−0.007, +0.015] | 0.471 | 1.000 | +0.015 / +0.004 / −0.007 | 2/3 | No rechaza H0 |
| H3a (PTQ) | Japón | +0.004 | [−0.003, +0.010] | 0.230 | 0.566 | −0.006 / +0.009 / +0.010 | 2/3 | No rechaza H0 |
| H3b (QAT) | India | −0.005 | [−0.020, +0.015] | 0.563 | 1.000 | −0.001 / −0.011 / −0.002 | 0/3 | No rechaza H0 |
| H3b (QAT) | Japón | +0.006 | [−0.001, +0.013] | 0.097 | 0.388 | +0.005 / +0.002 / +0.011 | 3/3 | No rechaza H0 |

- **PTQ:** en los dos datasets el alumno KD pierde 0.004 menos que el base. El efecto es pequeño (alrededor de un octavo de
  la pérdida total de ~0.033 en India), no significativo, y no se cumple en todas las semillas.
- **QAT:** el signo cambia entre datasets. En India la KD pierde un poco más (0/3 semillas a favor); en Japón, un poco
  menos (3/3), sin llegar a ser significativo.
- **Conclusión:** **la KD no reduce la pérdida de mAP por cuantización de forma demostrable**, ni con PTQ ni con QAT.
  Es la pregunta central del estudio y la respuesta es negativa en los dos datasets. Coincide con el antecedente de
  Karjol y Hanna (2026) en BDD100K (0.030 frente a 0.031). Rep.: no.

### P4 · H4a y H4b (C), H4c y H4d (E): ¿El alumno KD cuantizado está mejor calibrado?

| Hipótesis | Dataset | D | IC 95 % | p crudo | p Holm | D por semilla | Semillas a favor | Decisión |
|---|---|---|---|---|---|---|---|---|
| H4a (ECE, PTQ) | India | −0.016 | [−0.031, +0.013] | 0.249 | 1.000 | +0.007 / −0.024 / −0.032 | 1/3 | No rechaza H0 |
| H4a (ECE, PTQ) | Japón | **−0.025** | **[−0.035, −0.014]** | 0.001 | **0.005** | +0.014 / −0.049 / −0.040 | 1/3 | **Rechaza H0, en contra de la KD** |
| H4b (ECE, QAT) | India | −0.008 | [−0.027, +0.014] | 0.425 | 1.000 | +0.004 / −0.005 / −0.024 | 1/3 | No rechaza H0 |
| H4b (ECE, QAT) | Japón | +0.003 | [−0.006, +0.015] | 0.655 | 0.655 | −0.016 / +0.018 / +0.005 | 2/3 | No rechaza H0 |
| H4c (ΔECE, PTQ) | India | −0.007 | [−0.031, +0.021] | — | — | +0.012 / −0.014 / −0.019 | 1/3 | Exploratoria |
| H4c (ΔECE, PTQ) | Japón | −0.025 | [−0.034, −0.015] | — | — | +0.026 / −0.068 / −0.033 | 1/3 | Exploratoria |
| H4d (ΔECE, QAT) | India | +0.001 | [−0.027, +0.018] | — | — | +0.009 / +0.006 / −0.011 | 2/3 | Exploratoria |
| H4d (ΔECE, QAT) | Japón | +0.003 | [−0.006, +0.014] | — | — | −0.003 / −0.001 / +0.012 | 1/3 | Exploratoria |

- **India:** ninguna diferencia de calibración entre alumnos, ni con PTQ ni con QAT.
- **Japón, PTQ (H4a):** es el **único rechazo de H0 de todo el estudio, y va en contra de la KD**: tras la PTQ, el
  alumno KD queda peor calibrado que el base (ECE 0.134 frente a 0.109).
- **Por qué hay que leer H4a con cautela:**
  - Lo apoyan 2 de 3 semillas (s1 y s2); en s0 el signo es el contrario (favorece a la KD).
  - El efecto no viene de que la KD empeore, sino de que los alumnos base s1 y s2 **mejoran** su calibración al
    cuantizar (ECE 0.143 → 0.079 y 0.153 → 0.091), mientras los KD casi no cambian. Se ve en la gráfica
    `ece_por_semilla` y en H4c, que da el mismo D.
  - El bootstrap solo remuestrea imágenes de test: no incluye la variación entre semillas ni la del conjunto de
    calibración. En India, cambiar el conjunto de calibración movió el ECE de un mismo modelo entre 0.058 y 0.115.
  - No se repite en India.
- **QAT:** sin diferencia en ningún dataset. La QAT mejora la calibración de ambos alumnos por igual (ECE ~0.08–0.09).
- **Conclusión:** **la KD no mejora la calibración del modelo cuantizado ni hace que se deteriore menos.** El único
  resultado significativo es contrario a la hipótesis, inestable entre semillas y no replicado. Rep.: no.

### P5 · H5 (C): ¿Un alumno KD con PTQ alcanza a un alumno base con QAT?

| Dataset | D | IC 90 % | p crudo | p Holm | D por semilla | Semillas con D > −δ | Decisión |
|---|---|---|---|---|---|---|---|
| India | −0.019 | [−0.033, −0.009] | 0.847 | 1.000 | −0.033 / −0.022 / −0.002 | 1/3 | No se demuestra la no inferioridad |
| Japón | −0.005 | [−0.014, +0.004] | 0.189 | 0.566 | −0.011 / −0.002 / −0.002 | 2/3 | No se demuestra la no inferioridad |

- **Criterio:** hay no inferioridad si el límite inferior del IC 90 % supera −δ = −0.010 (1 punto de mAP@0.5).
- **India:** el alumno base con QAT es claramente mejor que el KD con PTQ (casi 2 puntos). Todo el IC está por debajo
  de 0.
- **Japón:** la distancia es menor (0.5 puntos), pero el IC llega a −0.014, más allá del margen, así que tampoco se
  demuestra.
- **Conclusión:** **la KD no sustituye a la QAT.** Si se necesita INT8 en GPU con poca pérdida, conviene invertir en
  QAT (o en la PTQ con ModelOpt) antes que en destilar. Rep.: no (no se demuestra en ninguno).

### Resumen de decisiones

| P | Hipótesis | Tipo | India | Japón | ¿Replica? |
|---|---|---|---|---|---|
| P1 | H1 | E | +0.006, IC con 0 | −0.004, IC con 0 | No |
| P2 | H2a | E | +0.010, IC con 0 (3/3 semillas) | +0.001, IC con 0 | No |
| P2 | H2b | E | +0.001, IC con 0 | +0.002, IC con 0 | No |
| P3 | H3a | C | No rechaza (p = 1.000) | No rechaza (p = 0.566) | No |
| P3 | H3b | C | No rechaza (p = 1.000) | No rechaza (p = 0.388) | No |
| P4 | H4a | C | No rechaza (p = 1.000) | **Rechaza, en contra de la KD (p = 0.005)** | No |
| P4 | H4b | C | No rechaza (p = 1.000) | No rechaza (p = 0.655) | No |
| P4 | H4c | E | −0.007, IC con 0 | −0.025, IC sin 0 (en contra de la KD) | No |
| P4 | H4d | E | +0.001, IC con 0 | +0.003, IC con 0 | No |
| P5 | H5 | C | No inferioridad no demostrada | No inferioridad no demostrada | No |

## 2.3 Gráficas

**Gráfico de bosque: todas las hipótesis en los dos datasets.** Cada punto es el D observado; la barra, su intervalo;
los círculos pequeños, el D de cada semilla. A la derecha de cada confirmatoria, su p de Holm.

![Gráfico de bosque de las hipótesis](results/figures/presentacion_final/bosque_hipotesis.png)

- Casi todas las barras cruzan el 0: no hay efectos claros de la KD.
- Los puntos de cada semilla se dispersan más que el propio intervalo: la variación entre entrenamientos pesa más que
  la diferencia entre base y KD.
- H5 de India queda entero a la izquierda de −δ: la QAT del alumno base gana con claridad.

**Distribución bootstrap de las 5 confirmatorias.** Si el 0 cae dentro de la franja (IC), no se rechaza H0.

![Distribuciones bootstrap de las confirmatorias](results/figures/presentacion_final/bootstrap_confirmatorias.png)

**Descomposición H2 = H1 + H3.** La ventaja del alumno KD cuantizado (H2) es la suma de su ventaja en FP32 (H1) y de
su menor pérdida (H3).

![Descomposición de H2](results/figures/presentacion_final/descomposicion_h2.png)

- En India con PTQ, la ventaja de +0.010 viene más de partir mejor en FP32 (+0.006) que de perder menos (+0.004).
- En Japón la KD parte peor en FP32 (−0.004), y perder un poco menos solo alcanza para empatar.

**Pérdida por cuantización de cada alumno, por semilla (P3).**

![Pérdida por semilla](results/figures/presentacion_final/perdida_por_semilla.png)

- Base y KD se mezclan: no hay un patrón en el que el KD pierda siempre menos.
- La QAT reduce la pérdida de todos los alumnos en India (de 0.024–0.042 a 0.004–0.022). En Japón la reduce menos.

**ECE de cada alumno, por semilla (P4).**

![ECE por semilla](results/figures/presentacion_final/ece_por_semilla.png)

- Explica H4a en Japón: dos alumnos base (s1, s2) bajan mucho su ECE con la PTQ, y eso crea la diferencia, no un
  empeoramiento del KD.
- La QAT lleva a todos los alumnos a un ECE parecido en los dos datasets.

## 2.4 Conclusión general

1. **La destilación CWD no protege a YOLO11n de la pérdida por cuantización INT8** (P3), ni con PTQ ni con QAT, en
   ninguno de los dos datasets.
2. **Tampoco mejora su calibración tras cuantizar** (P4). El único resultado significativo (Japón, PTQ) va en contra de
   la KD y es inestable entre semillas.
3. **La KD no mejora al alumno en FP32 de forma consistente** (P1), y lo que gana el alumno KD cuantizado en India con
   PTQ viene de ahí, no de perder menos (P2).
4. **Para reducir la pérdida INT8, el método de cuantización importa mucho más que la destilación** (P5): en India, la QAT y
   el esquema Q/DQ de ModelOpt reducen la pérdida de ~3.3 a ~0.6–1.3 puntos; en Japón, de ~2 a ~0.6–1.6. La KD la
   reduce como mucho 0.6 puntos, y sin significancia.
5. **La variación entre semillas es del mismo orden o mayor que los efectos estudiados.** Entrenar 3 semillas y
   reportar el signo por semilla fue necesario: con una sola corrida, como el antecedente, se habría podido concluir
   cualquier cosa.
