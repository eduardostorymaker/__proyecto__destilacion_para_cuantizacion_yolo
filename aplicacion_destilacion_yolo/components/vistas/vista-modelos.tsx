"use client";

import { useEffect, useState } from "react";
import { Award, Download, HardDrive, ShieldCheck } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { AccionModelo, InsigniaEstado } from "@/components/estado-modelo";
import { textoMap } from "@/components/selector-modelo";
import { CircleAlert } from "lucide-react";
import { descargarModelo, useEstadosModelos } from "@/lib/almacen-modelos";
import { DATASETS, formatoMB, MEJORES, modelosDe, umbralRecomendado } from "@/lib/datos";
import { cn } from "@/lib/utils";

function useUsoAlmacenamiento(dep: unknown) {
  const [uso, setUso] = useState<{ usado: number; cuota: number } | null>(null);
  useEffect(() => {
    navigator.storage?.estimate?.().then((e) => setUso({ usado: e.usage ?? 0, cuota: e.quota ?? 0 }));
  }, [dep]);
  return uso;
}

export function VistaModelos() {
  const estados = useEstadosModelos();
  const listos = Object.values(estados).filter((e) => e.tipo === "listo").length;
  const uso = useUsoAlmacenamiento(listos);

  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <span className="etiqueta-seccion">ONNX FP32 · verificación SHA-256</span>
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Modelos</h1>
        <p className="max-w-2xl text-sm text-muted-foreground">
          Para ejecutar un modelo en su dispositivo primero hay que descargarlo. Cada archivo se guarda en el navegador
          y se verifica con su huella SHA-256 antes de usarlo; si ya está descargado y la huella coincide, no se vuelve
          a descargar.
        </p>
        <div className="flex flex-wrap gap-x-5 gap-y-1 pt-1 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <ShieldCheck className="size-3.5" /> Verificación SHA-256 en cada carga
          </span>
          <span className="flex items-center gap-1.5">
            <HardDrive className="size-3.5" />
            {uso ? `${formatoMB(uso.usado)} usados de ${formatoMB(uso.cuota)} disponibles` : "Calculando espacio…"}
          </span>
        </div>
      </div>

      {DATASETS.map((d) => {
        const ms = modelosDe(d.id);
        const faltan = ms.filter((m) => estados[m.id]?.tipo === "no-descargado" || estados[m.id]?.tipo === "error");
        return (
          <section key={d.id} className="space-y-3">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-lg font-semibold">Entrenados con RDD2022 {d.etiqueta}</h2>
                <p className="text-sm text-muted-foreground">
                  3 alumnos base y 3 destilados (semillas 0, 1 y 2) · ONNX FP32 · entrada 640 × 640
                </p>
                <p className="mt-1 flex items-center gap-1.5 text-xs text-primary">
                  <Award className="size-3.5" /> Resaltada: la mejor semilla de cada tipo según la mAP@0.5 de prueba
                </p>
              </div>
              {faltan.length > 0 && (
                <Button variant="outline" size="sm" onClick={() => faltan.forEach((m) => void descargarModelo(m))}>
                  <Download /> Descargar los {faltan.length} ({formatoMB(faltan.reduce((s, m) => s + m.bytes, 0))})
                </Button>
              )}
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {ms.map((m) => {
                const e = estados[m.id];
                const mejor = MEJORES.has(m.id);
                return (
                  <Card
                    key={m.id}
                    size="sm"
                    className={cn(mejor && "bg-primary/[0.06] ring-2 ring-primary/60 shadow-[0_0_24px_-8px_var(--color-primary)]")}
                  >
                    <CardHeader>
                      <CardTitle className="flex items-center gap-2">
                        <span
                          className="size-2.5 rounded-full"
                          style={{ background: m.grupo === "kd" ? "var(--color-grupo-kd)" : "var(--color-grupo-base)" }}
                          aria-hidden
                        />
                        {m.nombre}
                      </CardTitle>
                      {mejor && (
                        <CardAction>
                          <Badge className="gap-1 bg-primary text-primary-foreground">
                            <Award className="size-3" /> Mejor {m.grupo === "kd" ? "destilado" : "base"}
                          </Badge>
                        </CardAction>
                      )}
                      <CardDescription>
                        {textoMap(m)} · AP bache {m.metricas.AP50_D40.toFixed(3)} ·{" "}
                        {formatoMB(m.bytes)}
                        <span className="mt-1 block text-xs">
                          Recomendado: confianza{" "}
                          <span className="tabular-nums font-medium text-primary">
                            {umbralRecomendado(m.id).umbral.toFixed(2)}
                          </span>{" "}
                          · NMS{" "}
                          <span className="tabular-nums font-medium text-primary">
                            {umbralRecomendado(m.id).iouNms.toFixed(2)}
                          </span>
                          {umbralRecomendado(m.id).agnostico ? " entre clases" : ""} (F2 en validación)
                        </span>
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="flex flex-wrap items-center justify-between gap-2">
                      <InsigniaEstado estado={e} />
                      <AccionModelo modelo={m} estado={e} compacto />
                    </CardContent>
                    {e?.tipo === "error" && (
                      <CardContent>
                        <p className="text-xs text-destructive">{e.mensaje}</p>
                      </CardContent>
                    )}
                  </Card>
                );
              })}
            </div>
          </section>
        );
      })}

      <Alert>
        <CircleAlert />
        <AlertTitle>Qué se ejecuta en el navegador</AlertTitle>
        <AlertDescription>
          La versión FP32 de cada alumno, con ONNX Runtime Web (WebGPU si el equipo lo permite; si no, WebAssembly). Las
          versiones INT8 del estudio (TensorRT y OpenVINO) no pueden ejecutarse en un navegador; sus resultados oficiales
          están en el Resumen.
        </AlertDescription>
      </Alert>
    </div>
  );
}
