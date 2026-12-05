"use client";

// Inferencia de YOLO11n (ONNX, salida [1, 8, 8400]) en el navegador con ONNX Runtime Web.
// Reproduce el pipeline de Ultralytics: letterbox a 640 × 640 con relleno gris (114), normalización a [0, 1],
// decodificación (cx, cy, w, h + 4 puntajes de clase ya con sigmoide), umbral de confianza y NMS por clase (IoU 0.7).

import type * as OrtTipos from "onnxruntime-web";
import type { CajaPred, ModeloInfo } from "@/lib/tipos";
import { aOriginal, candidatos, IOU_NMS, nms, parametrosLetterbox, type Letterbox, type OpcionesNms } from "@/lib/yolo";
import { leerModelo } from "@/lib/almacen-modelos";

const VERSION_ORT = "1.31.1"; // debe coincidir con package.json (los .wasm se sirven desde el CDN)
const TAM = 640;

export type Backend = "webgpu" | "wasm";

let ortPromesa: Promise<typeof OrtTipos> | null = null;
function cargarOrt() {
  ortPromesa ??= import("onnxruntime-web/webgpu").then((ort) => {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${VERSION_ORT}/dist/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    return ort as unknown as typeof OrtTipos;
  });
  return ortPromesa;
}

export function webgpuDisponible() {
  return typeof navigator !== "undefined" && "gpu" in navigator;
}

export interface Sesion {
  modelo: ModeloInfo;
  backend: Backend;
  sesion: OrtTipos.InferenceSession;
}

const sesiones = new Map<string, Promise<Sesion>>();

/** Crea (o reutiliza) la sesión de un modelo descargado. Intenta WebGPU y, si falla, usa WASM. */
export function obtenerSesion(modelo: ModeloInfo, preferido: Backend | "auto" = "auto"): Promise<Sesion> {
  const clave = `${modelo.id}|${preferido}`;
  if (!sesiones.has(clave)) {
    const p = (async () => {
      const ort = await cargarOrt();
      const buffer = await leerModelo(modelo);
      const intentos: Backend[] =
        preferido === "wasm" ? ["wasm"] : webgpuDisponible() ? ["webgpu", "wasm"] : ["wasm"];
      let ultimoError: unknown;
      for (const backend of intentos) {
        try {
          const sesion = await ort.InferenceSession.create(buffer, {
            executionProviders: [backend],
            graphOptimizationLevel: "all",
          });
          return { modelo, backend, sesion };
        } catch (e) {
          ultimoError = e;
        }
      }
      throw ultimoError instanceof Error ? ultimoError : new Error(String(ultimoError));
    })();
    p.catch(() => sesiones.delete(clave));
    sesiones.set(clave, p);
  }
  return sesiones.get(clave)!;
}

type Fuente = HTMLImageElement | HTMLVideoElement | HTMLCanvasElement;

function tamanoFuente(f: Fuente) {
  if (f instanceof HTMLVideoElement) return { w: f.videoWidth, h: f.videoHeight };
  if (f instanceof HTMLImageElement) return { w: f.naturalWidth, h: f.naturalHeight };
  return { w: f.width, h: f.height };
}

let lienzo: HTMLCanvasElement | null = null;

/** Letterbox de Ultralytics (centrado, relleno 114) y tensor CHW normalizado. */
function preprocesar(fuente: Fuente) {
  const { w, h } = tamanoFuente(fuente);
  const { r, nw, nh, izq, arr } = parametrosLetterbox(w, h, TAM);
  lienzo ??= document.createElement("canvas");
  lienzo.width = TAM;
  lienzo.height = TAM;
  const ctx = lienzo.getContext("2d", { willReadFrequently: true })!;
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, TAM, TAM);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(fuente, izq, arr, nw, nh);
  const px = ctx.getImageData(0, 0, TAM, TAM).data;
  const n = TAM * TAM;
  const datos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    datos[i] = px[i * 4] / 255;
    datos[n + i] = px[i * 4 + 1] / 255;
    datos[2 * n + i] = px[i * 4 + 2] / 255;
  }
  return { datos, r, izq, arr, w, h };
}

export interface Resultado {
  detecciones: CajaPred[]; // tras el umbral de confianza y el NMS, en coordenadas de la imagen original
  candidatos: CajaPred[]; // antes del NMS (entrada 640), para volver a aplicar otro NMS sin ejecutar el modelo
  letterbox: Letterbox;
  msPre: number;
  msInferencia: number;
  msPos: number;
  backend: Backend;
}

// Una sesión de ONNX Runtime Web no admite dos ejecuciones simultáneas (con WebGPU puede incluso cerrar la pestaña):
// las inferencias de cada sesión se encolan y se ejecutan de una en una.
const colas = new WeakMap<Sesion, Promise<unknown>>();

/** Detecta daños en una imagen, fotograma de video o canvas. */
export function detectar(
  s: Sesion,
  fuente: Fuente,
  conf = 0.25,
  opciones: OpcionesNms = { iou: IOU_NMS, agnostico: false },
): Promise<Resultado> {
  const previa = colas.get(s) ?? Promise.resolve();
  const actual = previa.then(
    () => ejecutar(s, fuente, conf, opciones),
    () => ejecutar(s, fuente, conf, opciones),
  );
  colas.set(s, actual.catch(() => undefined));
  return actual;
}

async function ejecutar(s: Sesion, fuente: Fuente, conf: number, opciones: OpcionesNms): Promise<Resultado> {
  const ort = await cargarOrt();
  const t0 = performance.now();
  const p = preprocesar(fuente);
  const tensor = new ort.Tensor("float32", p.datos, [1, 3, TAM, TAM]);
  const t1 = performance.now();
  const salidas = await s.sesion.run({ [s.sesion.inputNames[0]]: tensor });
  const out = salidas[s.sesion.outputNames[0]];
  const datos = (await out.getData()) as Float32Array;
  const t2 = performance.now();
  const [, filas, n] = out.dims as number[];
  const cands = candidatos(datos, filas - 4, n, conf);
  const letterbox = { r: p.r, izq: p.izq, arr: p.arr, w: p.w, h: p.h };
  const detecciones = aOriginal(nms(cands, opciones), letterbox);
  const t3 = performance.now();
  tensor.dispose?.();
  out.dispose?.();
  return {
    detecciones,
    candidatos: cands,
    letterbox,
    msPre: t1 - t0,
    msInferencia: t2 - t1,
    msPos: t3 - t2,
    backend: s.backend,
  };
}

export { contarAciertos } from "@/lib/yolo";
