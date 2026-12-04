"use client";

// Descarga, caché persistente y verificación SHA-256 de los modelos ONNX en el navegador del cliente.
// Los modelos se guardan con la Cache API (sobrevive a recargas y cierres del navegador). Un modelo solo se marca
// "listo" si la huella SHA-256 del archivo guardado coincide con la de data/modelos.json; si no coincide, se borra.

import { useSyncExternalStore } from "react";
import { MODELOS } from "@/lib/datos";
import type { ModeloInfo } from "@/lib/tipos";

const NOMBRE_CACHE = "modelos-yolo-v1";

export type Estado =
  | { tipo: "desconocido" }
  | { tipo: "no-descargado" }
  | { tipo: "descargando"; progreso: number }
  | { tipo: "verificando" }
  | { tipo: "listo" }
  | { tipo: "error"; mensaje: string };

const estados = new Map<string, Estado>(MODELOS.map((m) => [m.id, { tipo: "desconocido" }]));
const oyentes = new Set<() => void>();
let instantanea: Record<string, Estado> = Object.fromEntries(estados);
let inicializado = false;

function fijar(id: string, e: Estado) {
  estados.set(id, e);
  instantanea = Object.fromEntries(estados);
  oyentes.forEach((f) => f());
}

function suscribir(f: () => void) {
  oyentes.add(f);
  if (!inicializado) {
    inicializado = true;
    void revisarCache();
  }
  return () => oyentes.delete(f);
}

const SERVIDOR: Record<string, Estado> = Object.fromEntries(MODELOS.map((m) => [m.id, { tipo: "desconocido" }]));

/** Estado de todos los modelos; se actualiza en vivo (descargas, verificaciones, borrados). */
export function useEstadosModelos() {
  return useSyncExternalStore(suscribir, () => instantanea, () => SERVIDOR);
}

export async function sha256Hex(buffer: ArrayBuffer) {
  const h = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(h), (b) => b.toString(16).padStart(2, "0")).join("");
}

function cacheDisponible() {
  return typeof caches !== "undefined";
}

/** Al abrir la aplicación: ¿qué modelos ya están guardados? (la huella se verifica al cargarlos). */
async function revisarCache() {
  if (!cacheDisponible()) {
    MODELOS.forEach((m) => fijar(m.id, { tipo: "error", mensaje: "Este navegador no permite guardar modelos (se requiere HTTPS)" }));
    return;
  }
  const cache = await caches.open(NOMBRE_CACHE);
  await Promise.all(
    MODELOS.map(async (m) => {
      const r = await cache.match(m.url);
      fijar(m.id, r ? { tipo: "listo" } : { tipo: "no-descargado" });
    }),
  );
}

/** Descarga un modelo con progreso, verifica su huella y lo guarda en la caché. */
export async function descargarModelo(m: ModeloInfo) {
  const actual = estados.get(m.id);
  if (actual?.tipo === "descargando" || actual?.tipo === "verificando") return;
  try {
    fijar(m.id, { tipo: "descargando", progreso: 0 });
    if (navigator.storage?.persist) void navigator.storage.persist();
    const resp = await fetch(m.url, { cache: "no-store" });
    if (!resp.ok || !resp.body) throw new Error(`No se pudo descargar (${resp.status})`);
    const total = Number(resp.headers.get("content-length")) || m.bytes;
    const lector = resp.body.getReader();
    const partes: Uint8Array[] = [];
    let recibido = 0;
    for (;;) {
      const { done, value } = await lector.read();
      if (done) break;
      partes.push(value);
      recibido += value.length;
      fijar(m.id, { tipo: "descargando", progreso: Math.min(recibido / total, 1) });
    }
    const datos = new Uint8Array(recibido);
    let pos = 0;
    for (const p of partes) {
      datos.set(p, pos);
      pos += p.length;
    }
    fijar(m.id, { tipo: "verificando" });
    const huella = await sha256Hex(datos.buffer);
    if (huella !== m.sha256) throw new Error("La huella SHA-256 no coincide: el archivo está dañado");
    const cache = await caches.open(NOMBRE_CACHE);
    await cache.put(m.url, new Response(datos, { headers: { "content-type": "application/octet-stream" } }));
    fijar(m.id, { tipo: "listo" });
  } catch (e) {
    fijar(m.id, { tipo: "error", mensaje: e instanceof Error ? e.message : String(e) });
  }
}

/** Lee un modelo de la caché y verifica su huella; si no coincide, lo borra. */
export async function leerModelo(m: ModeloInfo): Promise<ArrayBuffer> {
  const cache = await caches.open(NOMBRE_CACHE);
  const r = await cache.match(m.url);
  if (!r) {
    fijar(m.id, { tipo: "no-descargado" });
    throw new Error("El modelo no está descargado");
  }
  const buffer = await r.arrayBuffer();
  if ((await sha256Hex(buffer)) !== m.sha256) {
    await cache.delete(m.url);
    fijar(m.id, { tipo: "error", mensaje: "Huella SHA-256 inválida: el modelo se borró, descárguelo de nuevo" });
    throw new Error("Huella SHA-256 inválida");
  }
  return buffer;
}

export async function borrarModelo(m: ModeloInfo) {
  const cache = await caches.open(NOMBRE_CACHE);
  await cache.delete(m.url);
  fijar(m.id, { tipo: "no-descargado" });
}
