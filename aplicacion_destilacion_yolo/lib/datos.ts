import modelosJson from "@/data/modelos.json";
import galeriaJson from "@/data/galeria.json";
import resumenJson from "@/data/resumen.json";
import umbralesJson from "@/data/umbrales.json";
import type { Dataset, FotoGaleria, ModeloInfo, Resumen } from "@/lib/tipos";

export const MODELOS = modelosJson as unknown as ModeloInfo[];
export const GALERIA = galeriaJson as unknown as FotoGaleria[];
export const RESUMEN = resumenJson as unknown as Resumen;

// Umbral de confianza recomendado de cada modelo, elegido en VALIDACIÓN (notebooks/umbral_confianza.ipynb)
interface UmbralModelo {
  umbral: number; // confianza recomendada
  iou_nms?: number; // IoU de NMS recomendado (búsqueda conjunta)
  agnostico?: boolean; // NMS entre clases
  criterio: string;
  umbral_solo_confianza?: number;
  umbrales: Record<string, number | null>;
}
const UMBRALES_MODELO = umbralesJson as Record<string, UmbralModelo>;
export const UMBRAL_ESTUDIO = 0.25;
export const IOU_NMS_ESTUDIO = 0.7;

/** Configuración recomendada de un modelo (F2 en validación): confianza, IoU de NMS y tipo de NMS. */
export function umbralRecomendado(id: string) {
  const u = UMBRALES_MODELO[id];
  return {
    umbral: u?.umbral ?? UMBRAL_ESTUDIO,
    iouNms: u?.iou_nms ?? IOU_NMS_ESTUDIO,
    agnostico: u?.agnostico ?? false,
    criterio: u?.criterio ?? "estudio",
  };
}

export const DATASETS: { id: Dataset; etiqueta: string }[] = [
  { id: "india", etiqueta: "India" },
  { id: "japan", etiqueta: "Japón" },
];

export const NOMBRES_CLASE: Record<string, string> = {
  D00: "Grieta longitudinal",
  D10: "Grieta transversal",
  D20: "Piel de cocodrilo",
  D40: "Bache",
};

// Un color por clase (cajas de detección); se usan siempre con la etiqueta de la clase, nunca solos.
export const COLORES_CLASE = ["#2a78d6", "#00957a", "#d99a00", "#d6409f"];

export const ETIQUETA_METODO: Record<string, string> = {
  fp32: "FP32",
  fp16: "PTQ FP16",
  int8: "PTQ INT8",
  mopt_int8: "PTQ-MO INT8",
  qat_int8: "QAT INT8",
};

export function modelosDe(dataset: Dataset) {
  return MODELOS.filter((m) => m.dataset === dataset);
}

/**
 * Mejor semilla de cada tipo (base y destilado) en cada dataset: la de mayor mAP@0.5 oficial (métrica principal del
 * estudio); en caso de empate, la de mayor mAP@0.5:0.95.
 */
export const MEJORES = new Set(
  DATASETS.flatMap((d) =>
    (["base", "kd"] as const).map(
      (g) =>
        modelosDe(d.id)
          .filter((m) => m.grupo === g)
          .sort((a, b) => b.metricas.mAP50 - a.metricas.mAP50 || b.metricas.mAP50_95 - a.metricas.mAP50_95)[0].id,
    ),
  ),
);

export function formatoMB(bytes: number) {
  return `${(bytes / 2 ** 20).toFixed(1)} MB`;
}
