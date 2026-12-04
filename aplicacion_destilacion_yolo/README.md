# Aplicación web: daños viales con YOLO11n destilado y cuantizado

Aplicación Next.js para **usar los alumnos YOLO11n ya entrenados** del proyecto (RDD2022 India y Japón) desde una PC o
un celular. La inferencia se ejecuta en el navegador del usuario con ONNX Runtime Web (WebGPU si el equipo lo permite;
si no, WebAssembly con varios hilos): ninguna imagen sale del dispositivo.

| Sección | Qué hace |
|---|---|
| `/` Resumen | Resultados oficiales del estudio: mAP de cada alumno, pérdida por método de cuantización, hipótesis, velocidad y recall por clase, en India y Japón |
| `/galeria` | 30 fotos de prueba (15 por dataset) con las cajas reales; detección con el modelo elegido en el dispositivo, comparada con la anotación y con el resultado oficial (TensorRT) |
| `/camara` | Dos modos. **Video:** detección en tiempo real (cámara trasera en el celular), umbral de confianza y FPS medidos. **Fotografía:** tomar una foto o subir una imagen, ver los daños detectados con su confianza, ajustar el umbral sin volver a ejecutar el modelo y descargar la imagen anotada |
| `/modelos` | Descarga de los 12 modelos (con su mAP@0.5 y mAP@0.5:0.95 oficiales, también visibles en el selector de modelo) , 6 por dataset, 10.1 MB cada uno; caché persistente en el navegador y verificación SHA-256 |

Plan y decisiones: [PLAN.md](PLAN.md).

## Ejecutar

```bash
npm install
npm run dev          # desarrollo: http://localhost:3000
npm run build && npm start   # producción
```

La cámara y la caché de modelos exigen un contexto seguro: `localhost` o HTTPS (Vercel lo da por defecto).

## Datos y modelos

`data/*.json`, `public/modelos/` y `public/galeria/` se generan desde el repositorio del proyecto (no se editan a mano):

```bash
# en WSL, con el venv del proyecto, desde la raíz del repositorio
python aplicacion_destilacion_yolo/scripts/preparar_datos.py
```

- **Modelos:** ONNX FP32 de los 6 alumnos de cada dataset (`runs/**/exports/*_tensorrt_fp32/best.onnx`), entrada
  `[1, 3, 640, 640]`, salida `[1, 8, 8400]` sin NMS. Huella SHA-256 en `data/modelos.json`.
- **Galería:** F1 por imagen (confianza ≥ 0.25, IoU ≥ 0.5, emparejamiento del ECE) promediado sobre los 6 alumnos;
  ≥ 2 cajas reales; primero las mejores de cada clase y luego las de mayor F1.
- **Resumen:** `results/metrics.csv`, `efficiency.csv`, `hypothesis_tests.csv`, `dataset_stats.csv` y el análisis por
  clase de ambos datasets.

## Cómo funciona la inferencia

- `lib/inferencia.ts`: letterbox de Ultralytics (640 × 640, relleno 114) en un `canvas`, sesión de ONNX Runtime Web
  (WebGPU → WASM) y una cola por sesión (una sesión no admite dos ejecuciones simultáneas).
- `lib/yolo.ts`: decodificación de la salida, umbral de confianza y NMS por clase (IoU 0.7, máx. 300), igual que
  Ultralytics. Sin dependencias del navegador.
- `lib/almacen-modelos.ts`: descarga con progreso, Cache API y verificación SHA-256 (Web Crypto) al descargar y al
  cargar; si la huella no coincide, el modelo se borra.

## Validación (2026-12-03)

1. **Posprocesado frente a Ultralytics** (`scripts/referencia_python.py` + `node scripts/validar_inferencia.mts`):
   con el mismo tensor de entrada, ONNX Runtime Web y `lib/yolo.ts` reproducen las detecciones de Ultralytics en 12
   casos (2 modelos × 3 fotos × 2 datasets): mismas detecciones, Δ coordenadas ≤ 0.24 px, Δ confianza ≤ 0.001.
2. **De punta a punta en Edge** (Playwright, ruta de prueba temporal): descarga, verificación SHA-256, ONNX Runtime
   Web desde el CDN con aislamiento de origen cruzado y preprocesado en `canvas`: las 26 detecciones en 12 fotos
   coinciden con las oficiales de TensorRT, tanto con WASM (~80 ms por imagen) como con WebGPU (~10–30 ms).
3. **Interfaz:** galería (descarga desde el botón, detección, cambio de foto) y cámara (cámara simulada, ~25 FPS con
   WebGPU) sin errores en la consola; diseño revisado en escritorio y a 390 px de ancho.

## Pendientes (Fase 2)

- **Modelos en el despliegue:** el `.gitignore` del repositorio excluye `*.onnx`, así que un despliegue desde git no
  incluiría `public/modelos/` (121 MB). Opciones: desplegar con la CLI de Vercel desde esta carpeta, o servir los
  modelos desde un *release* de GitHub o Vercel Blob (cambiando `url` en `data/modelos.json`).
- **Licencia de las fotos de RDD2022** antes de publicar.
- Prueba en un celular real (HTTPS) y, si conviene, variantes FP16 o INT8 (Q/DQ) para móviles.
