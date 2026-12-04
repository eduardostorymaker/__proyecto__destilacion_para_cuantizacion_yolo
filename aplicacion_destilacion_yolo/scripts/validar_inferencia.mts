// Valida la inferencia de la aplicación: ejecuta los ONNX con ONNX Runtime Web (WASM, en Node) sobre los tensores de
// entrada exactos de Ultralytics y aplica el posprocesado de lib/yolo.ts; compara con las detecciones de Ultralytics.
// Uso (después de scripts/referencia_python.py):  node scripts/validar_inferencia.mts

import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { contarAciertos, parametrosLetterbox, posprocesar } from "../lib/yolo.ts";
import type { CajaPred, CajaReal } from "../lib/tipos.ts";

const dir = new URL("./validacion/", import.meta.url);
const casos = JSON.parse(readFileSync(new URL("casos.json", dir), "utf-8")) as {
  nombre: string; onnx: string; ancho: number; alto: number; ultralytics: CajaPred[];
}[];
ort.env.wasm.numThreads = 1;

const sesiones = new Map<string, ort.InferenceSession>();
let peorCoord = 0, peorConf = 0, todoIgual = true;
for (const c of casos) {
  if (!sesiones.has(c.onnx)) {
    sesiones.set(c.onnx, await ort.InferenceSession.create(readFileSync(new URL(`../${c.onnx}`, import.meta.url)),
      { executionProviders: ["wasm"] }));
  }
  const s = sesiones.get(c.onnx)!;
  const b = readFileSync(new URL(`${c.nombre}.bin`, dir));
  const x = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const out = (await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, 640, 640]) }))[s.outputNames[0]];
  const [, filas, n] = out.dims as number[];
  const lb = { ...parametrosLetterbox(c.ancho, c.alto), w: c.ancho, h: c.alto };
  const web = posprocesar(out.data as Float32Array, filas - 4, n, 0.25, lb);
  // emparejar cada detección de Ultralytics con la del navegador de misma clase y mayor IoU
  const reales: CajaReal[] = c.ultralytics.map((u) => [u[0], u[2], u[3], u[4], u[5]]);
  const coinciden = contarAciertos(web, reales);
  let dCoord = 0, dConf = 0;
  for (const u of c.ultralytics) {
    const w = web.filter((v) => v[0] === u[0]).sort((a, b2) => Math.abs(a[1] - u[1]) - Math.abs(b2[1] - u[1]))[0];
    if (w) {
      dCoord = Math.max(dCoord, ...[2, 3, 4, 5].map((i) => Math.abs(w[i] - u[i])));
      dConf = Math.max(dConf, Math.abs(w[1] - u[1]));
    }
  }
  const igual = web.length === c.ultralytics.length && coinciden === c.ultralytics.length;
  todoIgual &&= igual;
  peorCoord = Math.max(peorCoord, dCoord);
  peorConf = Math.max(peorConf, dConf);
  console.log(`${igual ? "OK " : "DIF"} ${c.nombre}: web ${web.length} / Ultralytics ${c.ultralytics.length} detecciones,`
    + ` ${coinciden} coinciden; Δ coordenadas máx ${dCoord.toFixed(2)} px, Δ confianza máx ${dConf.toFixed(4)}`);
}
console.log(`\n${todoIgual ? "TODO OK" : "HAY DIFERENCIAS"}: Δ coordenadas máx ${peorCoord.toFixed(2)} px; Δ confianza máx ${peorConf.toFixed(4)}`);
