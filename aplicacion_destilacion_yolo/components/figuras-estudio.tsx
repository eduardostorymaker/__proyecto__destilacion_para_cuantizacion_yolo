import Image from "next/image";
import { Maximize2 } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { Dataset } from "@/lib/tipos";

/**
 * Figuras de presentacion_final.md (results/figures/presentacion_final/, copiadas a public/figuras/ por
 * scripts/preparar_datos.py). Los textos de lectura resumen los de ese documento.
 */
type InfoFigura = {
  titulo: string;
  descripcion: string;
  ancho: number;
  alto: number;
  lectura: string[];
  /** Ancho máximo de la imagen (figuras altas o pequeñas que no deben ocupar todo el ancho) */
  maximo?: string;
};

const FIGURAS: Record<string, InfoFigura> = {
  distribucion_clases: {
    titulo: "Instancias por clase",
    descripcion: "Partición completa (train + val + test); una imagen puede tener varias clases",
    ancho: 1344,
    alto: 509,
    lectura: [
      "India está muy desbalanceada: el bache (D40) tiene 47 veces más instancias que la grieta transversal (D10), que solo tiene 9 en test.",
      "Japón está casi balanceado (razón 2.8 entre la clase mayor y la menor) y funciona como control: las conclusiones sobre la destilación son las mismas.",
      "No se rebalanceó: base y destilado ven los mismos datos, las hipótesis son diferencias pareadas y la mAP ya pesa igual cada clase.",
    ],
  },
  ap_por_clase: {
    titulo: "AP@0.5 por clase",
    descripcion: "TensorRT, conjunto de prueba, media de 3 semillas (el maestro tiene una corrida)",
    ancho: 1560,
    alto: 556,
    lectura: [
      "La clase con más datos no siempre es la mejor detectada: en India el bache es mayoritario, pero la mejor AP es la de piel de cocodrilo (D20).",
      "La PTQ de TensorRT golpea más al bache en India (−0.056 en el base, −0.047 en el destilado); la QAT recupera casi todo.",
      "La destilación ayuda en baches en India y perjudica en Japón: su efecto por clase no es consistente.",
    ],
  },
  prf_por_clase: {
    titulo: "Precisión, recall y F1 por clase",
    descripcion: "Confianza ≥ 0.25 e IoU ≥ 0.5, el mismo punto de operación del ECE",
    ancho: 1738,
    alto: 1293,
    maximo: "max-w-5xl",
    lectura: [
      "La cuantización pierde recall, no precisión: con PTQ en India el recall macro del alumno base cae de 0.303 a 0.240.",
      "El recall de baches es la métrica del error más costoso: con PTQ baja de 0.329 a 0.250 en el base (1 de cada 4 baches se pierde); la QAT lo conserva.",
    ],
  },
  confusion: {
    titulo: "Matriz de confusión",
    descripcion: "Filas: clase real · columnas: clase predicha · «Fondo»: no detectado o falsa alarma",
    ancho: 1828,
    alto: 1189,
    lectura: [
      "El error dominante es no detectar: entre el 48 y el 68 % de los daños reales no se encuentran, y solo 1–2 % se detectan con la clase equivocada.",
      "Parte de las «falsas alarmas» pueden ser daños reales sin anotar: las anotaciones de RDD2022 no son exhaustivas.",
    ],
  },
  bosque_hipotesis: {
    titulo: "Todas las hipótesis en los dos datasets",
    descripcion: "D observado, su intervalo y el D de cada semilla; D > 0 favorece al alumno destilado",
    ancho: 1722,
    alto: 875,
    lectura: [
      "Casi todas las barras cruzan el 0: no hay efectos claros de la destilación.",
      "Los puntos por semilla se dispersan más que el propio intervalo: la variación entre entrenamientos pesa más que la diferencia entre alumnos.",
      "H5 de India queda entera a la izquierda de −δ: el alumno base con QAT gana con claridad al destilado con PTQ.",
    ],
  },
  bootstrap_confirmatorias: {
    titulo: "Distribución bootstrap de las 5 confirmatorias",
    descripcion: "1 000 remuestreos pareados de las imágenes de prueba; la franja es el intervalo de confianza",
    ancho: 1440,
    alto: 1482,
    maximo: "max-w-3xl",
    lectura: [
      "Si el 0 cae dentro de la franja, no se rechaza H0.",
      "El único rechazo tras Holm es H4a en Japón (calibración con PTQ), y va en contra de la destilación.",
    ],
  },
  descomposicion_h2: {
    titulo: "Descomposición H2 = H1 + H3",
    descripcion: "Ventaja del destilado cuantizado = ventaja en FP32 + menor pérdida al cuantizar",
    ancho: 1268,
    alto: 541,
    maximo: "max-w-4xl",
    lectura: [
      "En India con PTQ, la ventaja de +0.010 viene más de partir mejor en FP32 (+0.006) que de perder menos (+0.004).",
      "En Japón el destilado parte peor en FP32 (−0.004) y perder un poco menos solo alcanza para empatar.",
    ],
  },
  perdida_por_semilla: {
    titulo: "Pérdida de mAP@0.5 por cuantización, por semilla",
    descripcion: "FP32 − INT8 dentro de TensorRT, cada alumno por separado (P3)",
    ancho: 1391,
    alto: 598,
    lectura: [
      "Base y destilado se mezclan: no hay un patrón en el que el destilado pierda siempre menos.",
      "La QAT reduce la pérdida de todos los alumnos en India (de 0.024–0.042 a 0.004–0.022); en Japón la reduce menos.",
    ],
  },
  ece_por_semilla: {
    titulo: "ECE por semilla",
    descripcion: "Error de calibración de cada alumno en FP32, PTQ y QAT (P4); menor es mejor",
    ancho: 1390,
    alto: 598,
    lectura: [
      "Explica H4a en Japón: dos alumnos base (s1, s2) mejoran mucho su calibración con la PTQ; el destilado no empeora.",
      "La QAT lleva a todos los alumnos a un ECE parecido en los dos datasets.",
    ],
  },
};

/** Una figura del estudio: título, imagen (clic para verla completa) y puntos de lectura. */
export function Figura({ id, dataset, etiqueta }: { id: keyof typeof FIGURAS; dataset?: Dataset; etiqueta?: string }) {
  const f = FIGURAS[id];
  const src = `/figuras/${id}${dataset ? `_${dataset}` : ""}.png`;
  return (
    <Card className="min-w-0">
      <CardHeader>
        <CardTitle>
          {f.titulo}
          {etiqueta && <span className="font-normal text-muted-foreground"> · {etiqueta}</span>}
        </CardTitle>
        <CardDescription>{f.descripcion}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <a
          href={src}
          target="_blank"
          rel="noreferrer"
          className={`group relative mx-auto block overflow-hidden rounded-lg bg-white p-2 ring-1 ring-foreground/10 ${f.maximo ?? ""}`}
          aria-label={`Abrir «${f.titulo}» en tamaño completo`}
        >
          <Image
            src={src}
            alt={f.titulo}
            width={f.ancho}
            height={f.alto}
            sizes="(min-width: 1280px) 1200px, 100vw"
            className="h-auto w-full"
          />
          <span className="absolute right-2 top-2 rounded-md bg-black/60 p-1.5 text-white opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
            <Maximize2 className="size-3.5" />
          </span>
        </a>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted-foreground marker:text-primary">
          {f.lectura.map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}
