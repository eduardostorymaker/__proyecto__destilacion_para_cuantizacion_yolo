// Tipos de los datos generados por scripts/preparar_datos.py

export type Dataset = "india" | "japan";
export type Grupo = "base" | "kd";

export interface ModeloInfo {
  id: string; // p. ej. "india-student_kd_s0"
  dataset: Dataset;
  datasetEtiqueta: string;
  modelo: string; // student_{grupo}_s{semilla}
  grupo: Grupo;
  semilla: number;
  nombre: string;
  url: string;
  bytes: number;
  sha256: string;
  entrada: number; // 640
  clases: string[];
  metricas: { mAP50: number; mAP50_95: number; AP50_D40: number; P: number; R: number; ECE: number };
}

/** Caja: [clase, x1, y1, x2, y2] en píxeles de la imagen original. */
export type CajaReal = [number, number, number, number, number];
/** Detección: [clase, confianza, x1, y1, x2, y2] en píxeles de la imagen original. */
export type CajaPred = [number, number, number, number, number, number];

export interface FotoGaleria {
  id: string;
  dataset: Dataset;
  url: string;
  ancho: number;
  alto: number;
  f1Promedio: number;
  cajasReales: CajaReal[];
  prediccionesOficiales: Record<string, CajaPred[]>; // por modelo (student_…), TensorRT FP32, confianza ≥ 0.25
}

export interface FilaMetrica {
  modelo: string;
  grupo: "base" | "kd" | "maestro";
  semilla: number;
  formato: "pytorch" | "tensorrt" | "openvino";
  precision: string;
  mAP50: number | null;
  mAP50_95: number | null;
  AP50_D00: number | null;
  AP50_D10: number | null;
  AP50_D20: number | null;
  AP50_D40: number | null;
  P: number | null;
  R: number | null;
  ECE: number | null;
}

export interface FilaEficiencia {
  modelo: string;
  formato: string;
  precision: string;
  dispositivo: string;
  MB: number | null;
  latencia_ms: number | null;
  fps: number | null;
}

export interface FilaHipotesis {
  hipotesis: string;
  pregunta: string;
  tipo: string;
  contraste: string;
  estadistico: string;
  D_obs: number;
  IC_inf: number;
  IC_sup: number;
  nivel_IC: number;
  p_crudo: number | null;
  p_holm: number | null;
  decision: string;
  signos_por_semilla: string;
  D_por_semilla: string;
}

export interface ResumenDataset {
  etiqueta: string;
  clases: string[];
  metricas: FilaMetrica[];
  eficiencia: FilaEficiencia[];
  hipotesis: FilaHipotesis[];
  particion: { split: string; clase: string; imagenes: number; instancias: number }[];
  porClase: { grupo: string; metodo: string; clase: string; P: number | null; R: number | null; F1: number | null }[];
}

export interface Resumen {
  datasets: Record<Dataset, ResumenDataset>;
}
