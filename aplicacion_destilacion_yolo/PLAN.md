# Aplicación web: detección de daños viales con los alumnos YOLO11n

Plan acordado el 2026-12-02. **Fase 1 terminada el 2026-12-03** (ver [README.md](README.md): funcionamiento y
validación). Sigue la Fase 2: publicación en Vercel (resolver cómo servir los 121 MB de modelos, que el `.gitignore`
del repositorio excluye), licencia de las fotos y prueba en un celular real.

## Objetivo

Una aplicación web para **usar los modelos ya entrenados** del proyecto (destilación de conocimiento frente a pérdida
por cuantización en YOLO11n, RDD2022 India y Japón), desde una PC o un celular, con un diseño profesional, minimalista y
responsivo.

- **Stack:** Next.js (App Router), Tailwind CSS y shadcn/ui.
- **Inferencia en el navegador del cliente:** ONNX Runtime Web (WebGPU si el equipo lo tiene; si no, WASM).
- **Publicación:** Vercel (la cámara exige HTTPS; Vercel lo da por defecto).

## Decisiones tomadas

| Tema | Decisión |
|---|---|
| Modelos | **Solo los alumnos YOLO11n**: 3 base y 3 destilados (KD), semillas 0, 1 y 2, de India y de Japón. Sin el maestro |
| Publicación | Vercel |
| Galería | **Al menos 30 fotos** de prueba, elegidas entre las que **más aciertos** tuvieron (si no, no se verá nada) |
| Precisión en el navegador (Fase 1) | FP32 (los `.onnx` de `runs/exports/*_tensorrt_fp32/`) |

## Secciones de la aplicación

### 1. Resumen (`/`)

Comportamiento de cada modelo, con los **números oficiales** del estudio (medidos con TensorRT y OpenVINO), generados
desde los CSV del repositorio:

- Por alumno y dataset: mAP@0.5, mAP@0.5:0.95, AP de baches (D40), ECE.
- Pérdida por cuantización por método (PTQ FP16, PTQ INT8, PTQ-MO INT8, QAT INT8, OpenVINO INT8).
- Velocidad oficial (latencia y FPS en RTX 4060 e i7-12700KF) y tamaño de cada formato.
- Resultado de las hipótesis P1–P5 en India y Japón, con una conclusión breve.

Fuentes: `results/metrics.csv`, `results/japan/metrics.csv`, `results/tables/efficiency.csv`,
`results/tables/hypothesis_tests.csv`, `results/japan/tables/hypothesis_tests.csv`.

### 2. Galería (`/galeria`)

- Carrusel de ≥ 30 fotos de prueba (mitad India, mitad Japón), con selector de modelo.
- Para cada foto: cajas detectadas en el navegador, cajas reales (anotación) y, opcionalmente, las predicciones
  oficiales de la evaluación del estudio (ya guardadas en `runs/*/eval/*/predictions.json`), para comparar.
- Muestra el tiempo de inferencia en el dispositivo y los aciertos de la foto.

**Criterio de selección de las fotos** (en el script de preparación, regla fija y reproducible):
1. Para cada foto de prueba se calcula el F1 por imagen = 2 · aciertos / (detecciones + cajas reales), con confianza
   ≥ 0.25 e IoU ≥ 0.5 (mismo emparejamiento que el ECE), promediado sobre los 6 alumnos FP32 de su dataset.
2. Solo fotos con al menos 2 cajas reales (para que se vea algo).
3. Se toman las de mayor F1 (≥ 15 por dataset), procurando que aparezcan las 4 clases, en especial baches (D40).

### 3. Cámara (`/camara`)

- Selector de modelo; cámara trasera en el celular.
- Detección en tiempo real con cajas superpuestas y FPS medidos en el dispositivo.
- Velocidad esperada: PC con WebGPU ~20–60 FPS; celular ~3–10 FPS (a 640 × 640, la resolución del entrenamiento).

### Gestor de modelos (componente común)

- Lista de modelos con tamaño y estado: *no descargado* / *descargando (%)* / *listo y verificado* / *huella inválida*.
- Descarga con barra de progreso y guardado persistente en el navegador (Cache API u OPFS).
- **Verificación SHA-256** del archivo descargado (Web Crypto) contra `manifest.json`; si ya está descargado y la
  huella coincide, no se vuelve a descargar. Botón para borrar.

## Qué no se puede (y se explica en la app)

- Los INT8 exactos del paper (PTQ implícita de TensorRT, OpenVINO INT8) no corren en un navegador: la PTQ de TensorRT
  calibra dentro del motor y no existe como ONNX. La web ejecuta el mismo modelo en FP32 con otro motor; las métricas
  oficiales se muestran en el resumen.
- Las velocidades medidas en la web son las del dispositivo del usuario, no las del estudio. Se rotulan por separado.
- Los modelos usan entrada fija de 640 × 640; reducirla para móviles exigiría reexportar y cambiaría la precisión.

## Estructura prevista

```
aplicacion_destilacion_yolo/
├── PLAN.md
├── app/            Next.js: / (resumen) · /galeria · /camara
├── components/     shadcn/ui, selector de modelo, gestor de descargas, visor de cajas
├── lib/            inferencia (letterbox 640, decodificación YOLO11 [1, 8, 8400], NMS), caché + SHA-256, datos
├── public/
│   ├── modelos/    .onnx de los 12 alumnos (6 India + 6 Japón) + manifest.json (nombre, dataset, tamaño, sha256)
│   └── galeria/    ≥ 30 fotos + cajas reales + predicciones oficiales (JSON)
└── scripts/
    └── preparar_datos.py   genera manifest, resumen y galería desde el repositorio
```

## Fases

**Fase 1 (~2–3 h):**
1. `scripts/preparar_datos.py`: copiar los ONNX FP32 de los 12 alumnos, calcular huellas, generar `manifest.json`,
   el JSON del resumen y la galería (≥ 30 fotos con el criterio de arriba).
2. Proyecto base Next.js + Tailwind + shadcn, navegación y tema claro/oscuro.
3. Gestor de modelos (descarga, progreso, caché, verificación SHA-256, borrar).
4. Motor de inferencia en el navegador (ONNX Runtime Web, preprocesado, decodificación, NMS).
5. Secciones Resumen, Galería y Cámara.
6. Validación: las detecciones del navegador deben coincidir con las de Python (Ultralytics) en varias fotos.

**Fase 2:**
- Publicación en Vercel y prueba en celular (HTTPS).
- Variantes FP16 y, si ONNX Runtime Web lo soporta bien, PTQ-MO y QAT INT8 (ONNX con nodos Q/DQ).
- Ajustes de rendimiento en móviles.

## Pendientes antes de publicar

- **Licencia de las fotos de RDD2022:** revisar los términos del dataset antes de publicar las ≥ 30 imágenes en Vercel
  e incluir la atribución (Arya *et al.*, 2024).
- **Tamaño del despliegue:** 12 modelos × ~10 MB ≈ 120 MB de ONNX en `public/`; verificar los límites del plan de Vercel
  (si no alcanza, servir los modelos desde un *release* de GitHub u otro almacenamiento).
