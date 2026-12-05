// Posprocesado de YOLO11 (sin dependencias del navegador, para poder probarlo en Node).
// Salida del modelo: [1, 4 + nc, N] con (cx, cy, w, h) en píxeles de la entrada 640 × 640 y nc puntajes de clase
// (ya con sigmoide). Igual que Ultralytics predict: una clase por caja (la de mayor puntaje), umbral de confianza,
// NMS por clase (o entre clases), máximo 300 detecciones y cajas devueltas a la imagen original.
// Se separa en candidatos → NMS → coordenadas originales para poder cambiar el NMS sin volver a ejecutar el modelo.

import type { CajaPred, CajaReal } from "./tipos";

export const IOU_NMS = 0.7; // valor del estudio (Ultralytics por defecto)
export const MAX_DET = 300;

export interface Letterbox {
  r: number; // escala aplicada a la imagen original
  izq: number; // relleno a la izquierda (px de la entrada)
  arr: number; // relleno arriba
  w: number; // ancho original
  h: number; // alto original
}

export interface OpcionesNms {
  iou: number;
  agnostico: boolean; // true: suprime también cajas superpuestas de otra clase
}

/** Parámetros del letterbox de Ultralytics (centrado) para una imagen w × h y entrada tam × tam. */
export function parametrosLetterbox(w: number, h: number, tam = 640) {
  const r = Math.min(tam / w, tam / h);
  const nw = Math.round(w * r);
  const nh = Math.round(h * r);
  return { r, nw, nh, izq: Math.round((tam - nw) / 2 - 0.1), arr: Math.round((tam - nh) / 2 - 0.1) };
}

export function iou(a: CajaPred, b: CajaPred) {
  const x1 = Math.max(a[2], b[2]);
  const y1 = Math.max(a[3], b[3]);
  const x2 = Math.min(a[4], b[4]);
  const y2 = Math.min(a[5], b[5]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const area = (c: CajaPred) => (c[4] - c[2]) * (c[5] - c[3]);
  return inter / Math.max(area(a) + area(b) - inter, 1e-9);
}

/** Cajas con confianza ≥ conf, en coordenadas de la entrada 640, ordenadas de mayor a menor confianza. */
export function candidatos(salida: Float32Array, nc: number, n: number, conf: number): CajaPred[] {
  const out: CajaPred[] = [];
  for (let a = 0; a < n; a++) {
    let mejor = 0;
    let clase = 0;
    for (let c = 0; c < nc; c++) {
      const s = salida[(4 + c) * n + a];
      if (s > mejor) {
        mejor = s;
        clase = c;
      }
    }
    if (mejor < conf) continue;
    const cx = salida[a];
    const cy = salida[n + a];
    const bw = salida[2 * n + a];
    const bh = salida[3 * n + a];
    out.push([clase, mejor, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]);
  }
  return out.sort((x, y) => y[1] - x[1]);
}

/** NMS voraz sobre cajas ordenadas por confianza (por clase, o entre clases si `agnostico`). */
export function nms(cajas: CajaPred[], { iou: umbral, agnostico }: OpcionesNms, maxDet = MAX_DET): CajaPred[] {
  const elegidas: CajaPred[] = [];
  for (const c of cajas) {
    if (elegidas.length >= maxDet) break;
    if (elegidas.every((e) => (!agnostico && e[0] !== c[0]) || iou(e, c) < umbral)) elegidas.push(c);
  }
  return elegidas;
}

/** De coordenadas de la entrada 640 a la imagen original (deshace el letterbox y recorta a los bordes). */
export function aOriginal(cajas: CajaPred[], lb: Letterbox): CajaPred[] {
  const lim = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  return cajas.map(([c, s, x1, y1, x2, y2]) => [
    c,
    s,
    lim((x1 - lb.izq) / lb.r, lb.w),
    lim((y1 - lb.arr) / lb.r, lb.h),
    lim((x2 - lb.izq) / lb.r, lb.w),
    lim((y2 - lb.arr) / lb.r, lb.h),
  ]);
}

/** Candidatos → NMS → imagen original (por defecto, el NMS del estudio: IoU 0.7 por clase). */
export function posprocesar(
  salida: Float32Array,
  nc: number,
  n: number,
  conf: number,
  lb: Letterbox,
  opciones: OpcionesNms = { iou: IOU_NMS, agnostico: false },
): CajaPred[] {
  return aOriginal(nms(candidatos(salida, nc, n, conf), opciones), lb);
}

/** Aciertos con el mismo emparejamiento del estudio (voraz por confianza, IoU ≥ 0.5, misma clase). */
export function contarAciertos(pred: CajaPred[], reales: CajaReal[]) {
  const libre = reales.map(() => true);
  let ok = 0;
  for (const d of [...pred].sort((a, b) => b[1] - a[1])) {
    let mejor = -1;
    let mejorIou = 0;
    reales.forEach((g, j) => {
      if (!libre[j]) return;
      const v = iou(d, [g[0], 1, g[1], g[2], g[3], g[4]]);
      if (v > mejorIou) {
        mejorIou = v;
        mejor = j;
      }
    });
    if (mejor >= 0 && mejorIou >= 0.5) {
      libre[mejor] = false;
      if (reales[mejor][0] === d[0]) ok++;
    }
  }
  return ok;
}
