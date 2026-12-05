"use client";

import { useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Figura } from "@/components/figuras-estudio";
import { DATASETS, ETIQUETA_METODO, NOMBRES_CLASE, RESUMEN } from "@/lib/datos";
import type { Dataset, FilaMetrica, ResumenDataset } from "@/lib/tipos";

const PREGUNTAS: Record<string, string> = {
  P1: "¿La destilación mejora al alumno en FP32?",
  P2: "¿El alumno destilado cuantizado supera al base cuantizado?",
  P3: "¿La destilación reduce la pérdida por cuantización?",
  P4: "¿El alumno destilado cuantizado está mejor calibrado?",
  P5: "¿Destilado + PTQ alcanza a base + QAT?",
};
const METODOS: [string, string][] = [
  ["tensorrt", "fp16"],
  ["tensorrt", "int8"],
  ["tensorrt", "mopt_int8"],
  ["tensorrt", "qat_int8"],
  ["openvino", "int8"],
];

const f3 = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(3));
const media = (xs: (number | null)[]) => {
  const v = xs.filter((x): x is number => x != null);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};
const alumnos = (r: ResumenDataset) => r.metricas.filter((m) => m.grupo !== "maestro");
const fila = (r: ResumenDataset, modelo: string, formato: string, prec: string) =>
  r.metricas.find((m) => m.modelo === modelo && m.formato === formato && m.precision === prec);

/** Pérdida media de mAP@0.5 (FP32 − cuantizado, dentro del mismo motor) de un grupo de alumnos. */
function perdida(r: ResumenDataset, grupo: string, formato: string, prec: string) {
  const ms = [...new Set(alumnos(r).filter((m) => m.grupo === grupo).map((m) => m.modelo))];
  return media(
    ms.map((m) => {
      const ref = fila(r, m, formato, "fp32");
      const q = fila(r, m, formato, prec);
      return ref?.mAP50 != null && q?.mAP50 != null ? ref.mAP50 - q.mAP50 : null;
    }),
  );
}

function Indicador({ valor, etiqueta, detalle }: { valor: string; etiqueta: string; detalle: string }) {
  return (
    <Card
      size="sm"
      className="relative before:absolute before:inset-x-0 before:top-0 before:h-px before:bg-gradient-to-r before:from-transparent before:via-primary/70 before:to-transparent"
    >
      <CardContent className="space-y-1">
        <p className="text-2xl font-semibold tabular-nums tracking-tight text-primary">{valor}</p>
        <p className="text-sm font-medium">{etiqueta}</p>
        <p className="text-xs text-muted-foreground">{detalle}</p>
      </CardContent>
    </Card>
  );
}

function Punto({ grupo }: { grupo: string }) {
  return (
    <span
      className="inline-block size-2 rounded-full"
      style={{ background: grupo === "kd" ? "var(--color-grupo-kd)" : "var(--color-grupo-base)" }}
      aria-hidden
    />
  );
}

function BarraPerdida({ valor, maximo }: { valor: number | null; maximo: number }) {
  if (valor == null) return <span className="text-muted-foreground">—</span>;
  const ancho = Math.max(0, Math.min(1, valor / maximo)) * 100;
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-muted sm:w-24">
        <div className="h-full rounded-full bg-primary" style={{ width: `${ancho}%` }} />
      </div>
      <span className="tabular-nums">{valor.toFixed(3)}</span>
    </div>
  );
}

function SeccionDataset({ id, r }: { id: Dataset; r: ResumenDataset }) {
  const fp32 = alumnos(r)
    .filter((m) => m.formato === "tensorrt" && m.precision === "fp32")
    .sort((a, b) => a.grupo.localeCompare(b.grupo) || a.semilla - b.semilla);
  const maxPerdida = Math.max(
    0.01,
    ...METODOS.flatMap(([f, p]) => ["base", "kd"].map((g) => perdida(r, g, f, p) ?? 0)),
  );
  const efic = [
    ["tensorrt", "fp32"],
    ["tensorrt", "fp16"],
    ["tensorrt", "int8"],
    ["tensorrt", "mopt_int8"],
    ["tensorrt", "qat_int8"],
    ["openvino", "fp32"],
    ["openvino", "int8"],
  ].map(([f, p]) => {
    const xs = r.eficiencia.filter((e) => e.formato === f && e.precision === p && e.modelo.startsWith("student"));
    return {
      f,
      p,
      lat: media(xs.map((x) => x.latencia_ms)),
      fps: media(xs.map((x) => x.fps)),
      mb: media(xs.map((x) => x.MB)),
    };
  });
  const recall = (g: string, met: string, c: string) => r.porClase.find((x) => x.grupo === g && x.metodo === met && x.clase === c)?.R;

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Alumnos en FP32</CardTitle>
            <CardDescription>Conjunto de prueba, TensorRT FP32</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Modelo</TableHead>
                  <TableHead className="text-right">mAP@0.5</TableHead>
                  <TableHead className="text-right">AP bache</TableHead>
                  <TableHead className="text-right">ECE</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {fp32.map((m: FilaMetrica) => (
                  <TableRow key={m.modelo}>
                    <TableCell>
                      <span className="flex items-center gap-2">
                        <Punto grupo={m.grupo} />
                        {m.grupo === "kd" ? "Destilado" : "Base"} s{m.semilla}
                      </span>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{f3(m.mAP50)}</TableCell>
                    <TableCell className="text-right tabular-nums">{f3(m.AP50_D40)}</TableCell>
                    <TableCell className="text-right tabular-nums">{f3(m.ECE)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Pérdida de mAP@0.5 al cuantizar</CardTitle>
            <CardDescription>FP32 − cuantizado, dentro del mismo motor; media de 3 semillas</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Método</TableHead>
                  <TableHead>
                    <span className="flex items-center gap-1.5">
                      <Punto grupo="base" /> Base
                    </span>
                  </TableHead>
                  <TableHead>
                    <span className="flex items-center gap-1.5">
                      <Punto grupo="kd" /> Destilado
                    </span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {METODOS.map(([f, p]) => (
                  <TableRow key={f + p}>
                    <TableCell>
                      {f === "openvino" ? "OpenVINO INT8 (CPU)" : ETIQUETA_METODO[p]}
                    </TableCell>
                    <TableCell>
                      <BarraPerdida valor={perdida(r, "base", f, p)} maximo={maxPerdida} />
                    </TableCell>
                    <TableCell>
                      <BarraPerdida valor={perdida(r, "kd", f, p)} maximo={maxPerdida} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Hipótesis</CardTitle>
          <CardDescription>
            D &gt; 0 favorece al alumno destilado. Confirmatorias con valor p ajustado por Holm; exploratorias solo con
            intervalo de confianza.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Pregunta</TableHead>
                <TableHead>Hip.</TableHead>
                <TableHead className="text-right">D [IC]</TableHead>
                <TableHead className="text-right">p (Holm)</TableHead>
                <TableHead>Resultado</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {r.hipotesis.map((h) => {
                const sig = h.p_holm != null && h.p_holm < 0.05;
                return (
                  <TableRow key={h.hipotesis}>
                    <TableCell className="max-w-56 whitespace-normal text-xs sm:max-w-none sm:text-sm">
                      {PREGUNTAS[h.pregunta]}
                    </TableCell>
                    <TableCell className="font-medium">{h.hipotesis}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {h.D_obs >= 0 ? "+" : ""}
                      {h.D_obs.toFixed(3)} [{h.IC_inf.toFixed(3)}, {h.IC_sup.toFixed(3)}]
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{h.p_holm == null ? "—" : h.p_holm.toFixed(3)}</TableCell>
                    <TableCell>
                      {h.tipo === "exploratoria" ? (
                        <Badge variant="outline">Exploratoria</Badge>
                      ) : sig ? (
                        <Badge variant="destructive">Significativa{h.D_obs < 0 ? " (en contra)" : ""}</Badge>
                      ) : (
                        <Badge variant="secondary">No significativa</Badge>
                      )}
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Velocidad oficial</CardTitle>
            <CardDescription>
              Media de los 6 alumnos, batch 1, 640 × 640; GPU RTX 4060 (TensorRT) y CPU i7-12700KF (OpenVINO)
              {id === "japan" && " · medición de verificación"}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Formato</TableHead>
                  <TableHead className="text-right">Latencia</TableHead>
                  <TableHead className="text-right">FPS</TableHead>
                  <TableHead className="text-right">Tamaño</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {efic.map((e) => (
                  <TableRow key={e.f + e.p}>
                    <TableCell>
                      {e.f === "tensorrt" ? "GPU" : "CPU"} · {e.f === "openvino" && e.p === "int8" ? "INT8" : ETIQUETA_METODO[e.p]}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{e.lat == null ? "—" : `${e.lat.toFixed(2)} ms`}</TableCell>
                    <TableCell className="text-right tabular-nums">{e.fps == null ? "—" : Math.round(e.fps)}</TableCell>
                    <TableCell className="text-right tabular-nums">{e.mb == null ? "—" : `${e.mb.toFixed(1)} MB`}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recall por clase</CardTitle>
            <CardDescription>Proporción de daños reales detectados (confianza ≥ 0.25, IoU ≥ 0.5)</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Clase</TableHead>
                  <TableHead className="text-right">Base FP32</TableHead>
                  <TableHead className="text-right">Base PTQ</TableHead>
                  <TableHead className="text-right">Dest. FP32</TableHead>
                  <TableHead className="text-right">Dest. PTQ</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {r.clases.map((c) => (
                  <TableRow key={c}>
                    <TableCell>
                      <span className="font-medium">{c}</span>{" "}
                      <span className="hidden text-muted-foreground sm:inline">{NOMBRES_CLASE[c]}</span>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{f3(recall("base", "fp32", c))}</TableCell>
                    <TableCell className="text-right tabular-nums">{f3(recall("base", "int8", c))}</TableCell>
                    <TableCell className="text-right tabular-nums">{f3(recall("kd", "fp32", c))}</TableCell>
                    <TableCell className="text-right tabular-nums">{f3(recall("kd", "int8", c))}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>

      <div className="space-y-1 pt-2">
        <span className="etiqueta-seccion">Análisis por clase · {id === "india" ? "India" : "Japón"}</span>
        <h3 className="text-lg font-semibold tracking-tight">¿En qué clases acierta y qué errores comete?</h3>
      </div>
      <Figura id="ap_por_clase" dataset={id} />
      <Figura id="confusion" dataset={id} />
      <Figura id="prf_por_clase" dataset={id} />
    </div>
  );
}

export function VistaResumen() {
  const [dataset, setDataset] = useState<Dataset>("india");
  const rIn = RESUMEN.datasets.india;
  const rJp = RESUMEN.datasets.japan;
  // Rango de la pérdida media de ambos alumnos (base y destilado) en ambos datasets
  const rango = (p: string) => {
    const xs = [rIn, rJp]
      .flatMap((r) => ["base", "kd"].map((g) => perdida(r, g, "tensorrt", p)))
      .filter((x): x is number => x != null);
    return `${Math.min(...xs).toFixed(3)}–${Math.max(...xs).toFixed(3)}`;
  };
  const h3a = [rIn, rJp].map((r) => r.hipotesis.find((h) => h.hipotesis === "H3a")!.D_obs);
  const latGpu = (p: string) => media(rIn.eficiencia.filter((e) => e.formato === "tensorrt" && e.precision === p && e.modelo.startsWith("student")).map((e) => e.latencia_ms));

  return (
    <div className="space-y-10">
      <section className="space-y-4">
        <span className="etiqueta-seccion">Estudio · RDD2022 India y Japón · YOLO11n</span>
        <h1 className="max-w-3xl text-3xl font-semibold tracking-tight text-balance sm:text-4xl">
          ¿Protege la destilación de conocimiento a un detector ligero de la pérdida por cuantización?
        </h1>
        <p className="max-w-2xl text-muted-foreground">
          Se entrenaron alumnos YOLO11n con y sin destilación (CWD, maestro YOLO11m), tres semillas cada uno, y se
          cuantizaron a INT8 con PTQ y QAT. La destilación no redujo de forma significativa la pérdida por cuantización:
          lo decisivo fue el método de cuantización.
        </p>
        <div className="flex flex-wrap gap-2">
          <Button nativeButton={false} render={<Link href="/galeria" />}>
            Probar en la galería <ArrowRight />
          </Button>
          <Button variant="outline" nativeButton={false} render={<Link href="/camara" />}>
            Usar la cámara
          </Button>
        </div>
      </section>

      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Indicador
          valor={rango("int8")}
          etiqueta="Pérdida con PTQ INT8 (TensorRT)"
          detalle="mAP@0.5 perdida por los alumnos, India y Japón"
        />
        <Indicador
          valor={rango("mopt_int8")}
          etiqueta="Pérdida con ModelOpt (Q/DQ)"
          detalle="El esquema de cuantización explícito pierde mucho menos"
        />
        <Indicador
          valor={`+${Math.min(...h3a).toFixed(3)}`}
          etiqueta="Ventaja de la destilación"
          detalle="Pérdida evitada con PTQ en ambos datasets; no significativa"
        />
        <Indicador
          valor={`${((latGpu("fp32") ?? 0) / (latGpu("int8") ?? 1)).toFixed(1)}×`}
          etiqueta="INT8 frente a FP32 en GPU"
          detalle={`${latGpu("int8")?.toFixed(2)} ms frente a ${latGpu("fp32")?.toFixed(2)} ms por imagen`}
        />
      </section>

      <section className="space-y-4">
        <div className="space-y-1">
          <span className="etiqueta-seccion">Dataset</span>
          <h2 className="text-xl font-semibold tracking-tight">Dos datasets con distribuciones opuestas</h2>
        </div>
        <Figura id="distribucion_clases" />
      </section>

      <section className="space-y-4">
        <div className="space-y-1">
          <span className="etiqueta-seccion">Resultados por dataset</span>
          <h2 className="text-xl font-semibold tracking-tight">Detalle de los modelos</h2>
        </div>
        <Tabs value={dataset} onValueChange={(v) => setDataset(v as Dataset)}>
          <TabsList>
            {DATASETS.map((d) => (
              <TabsTrigger key={d.id} value={d.id}>
                {d.etiqueta}
              </TabsTrigger>
            ))}
          </TabsList>
          {DATASETS.map((d) => (
            <TabsContent key={d.id} value={d.id} className="pt-2">
              <SeccionDataset id={d.id} r={RESUMEN.datasets[d.id]} />
            </TabsContent>
          ))}
        </Tabs>
      </section>

      <section className="space-y-4">
        <div className="space-y-1">
          <span className="etiqueta-seccion">Hipótesis · India y Japón</span>
          <h2 className="text-xl font-semibold tracking-tight">Gráficas de los contrastes</h2>
          <p className="max-w-3xl text-sm text-muted-foreground">
            Bootstrap pareado (1 000 remuestreos) por dataset; confirmatorias con corrección de Holm. Ningún resultado
            se replica entre los dos datasets.
          </p>
        </div>
        <Figura id="bosque_hipotesis" />
        <Figura id="bootstrap_confirmatorias" />
        <Figura id="descomposicion_h2" />
        <div className="grid gap-6 xl:grid-cols-2">
          <Figura id="perdida_por_semilla" />
          <Figura id="ece_por_semilla" />
        </div>
      </section>
    </div>
  );
}
