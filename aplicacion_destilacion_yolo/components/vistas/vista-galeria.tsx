"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Cpu, Loader2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { CapaCajas, LeyendaClases } from "@/components/capa-cajas";
import { SelectorModelo } from "@/components/selector-modelo";
import { useEstadosModelos } from "@/lib/almacen-modelos";
import { DATASETS, GALERIA, IOU_NMS_ESTUDIO, MEJORES, MODELOS, NOMBRES_CLASE, UMBRAL_ESTUDIO } from "@/lib/datos";
import { contarAciertos, detectar, obtenerSesion, type Resultado } from "@/lib/inferencia";
import type { Dataset } from "@/lib/tipos";
import { cn } from "@/lib/utils";

const CLASES = ["D00", "D10", "D20", "D40"];
// La galería usa el punto de operación del estudio (el mismo de las métricas oficiales y del ECE)
const NMS_GALERIA = { iou: IOU_NMS_ESTUDIO, agnostico: false };

export function VistaGaleria() {
  const [dataset, setDataset] = useState<Dataset>("india");
  const [indice, setIndice] = useState(0);
  // Por defecto, la mejor semilla del alumno destilado de India (mayor mAP@0.5)
  const [modeloId, setModeloId] = useState(() => [...MEJORES].find((id) => id.startsWith("india-student_kd"))!);
  const [verReales, setVerReales] = useState(true);
  const [verOficial, setVerOficial] = useState(false);
  // Resultado y error se guardan con la clave (foto + modelo) a la que corresponden: así no hace falta limpiarlos
  // al cambiar de foto o de modelo, y "detectando" se deriva de que falte el resultado de la clave actual.
  const [salida, setSalida] = useState<{ clave: string; r?: Resultado; error?: string } | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const estados = useEstadosModelos();

  const fotos = useMemo(() => GALERIA.filter((f) => f.dataset === dataset), [dataset]);
  const foto = fotos[Math.min(indice, fotos.length - 1)];
  const modelo = MODELOS.find((m) => m.id === modeloId)!;
  const listo = estados[modelo.id]?.tipo === "listo";
  const oficiales = foto.prediccionesOficiales[modelo.modelo] ?? [];

  const cambiarDataset = (d: Dataset) => {
    setDataset(d);
    setIndice(0);
    setModeloId(`${d}-${modelo.modelo}`);
  };
  const mover = useCallback(
    (paso: number) => setIndice((i) => (i + paso + fotos.length) % fotos.length),
    [fotos.length],
  );

  useEffect(() => {
    const tecla = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") mover(1);
      if (e.key === "ArrowLeft") mover(-1);
    };
    window.addEventListener("keydown", tecla);
    return () => window.removeEventListener("keydown", tecla);
  }, [mover]);

  const clave = `${foto.url}|${modelo.id}`;

  // Inferencia en el dispositivo cuando el modelo está listo y la foto ya cargó. La piden tanto el efecto (foto ya
  // en caché) como el onLoad de la imagen: `pedida` evita ejecutar dos veces la misma foto con el mismo modelo.
  const pedida = useRef<string | null>(null);
  const inferir = useCallback(async () => {
    const img = imgRef.current;
    if (!listo || !img || !img.complete || img.naturalWidth === 0 || pedida.current === clave) return;
    pedida.current = clave;
    try {
      const s = await obtenerSesion(modelo);
      const r = await detectar(s, img, UMBRAL_ESTUDIO, NMS_GALERIA);
      setSalida({ clave, r });
    } catch (e) {
      pedida.current = null;
      setSalida({ clave, error: e instanceof Error ? e.message : String(e) });
    }
  }, [listo, modelo, clave]);

  useEffect(() => {
    void inferir();
  }, [inferir]);

  const resultado = salida?.clave === clave ? salida.r : undefined;
  const error = salida?.clave === clave ? salida.error : undefined;
  const cargando = listo && !resultado && !error;

  const predichas = verOficial || !listo ? oficiales : (resultado?.detecciones ?? []);
  const aciertos = contarAciertos(predichas, foto.cajasReales);

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <span className="etiqueta-seccion">Conjunto de prueba · inferencia en el dispositivo</span>
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Galería</h1>
        <p className="max-w-2xl text-sm text-muted-foreground">
          {GALERIA.length} fotos del conjunto de prueba (no usadas para entrenar), elegidas entre las que más aciertos
          tuvieron. Elija un modelo: la detección se ejecuta en su dispositivo y se compara con la anotación real.
        </p>
      </div>

      <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center">
        <Tabs value={dataset} onValueChange={(v) => cambiarDataset(v as Dataset)}>
          <TabsList>
            {DATASETS.map((d) => (
              <TabsTrigger key={d.id} value={d.id}>
                {d.etiqueta}
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
        <SelectorModelo dataset={dataset} valor={modeloId} onCambio={setModeloId} />
      </div>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="space-y-3">
          <div className="relative overflow-hidden rounded-xl border bg-muted">
            {/* eslint-disable-next-line @next/next/no-img-element -- la inferencia necesita el elemento <img> original */}
            <img
              ref={imgRef}
              key={foto.url}
              src={foto.url}
              alt={`Foto de prueba ${foto.id} (${dataset === "india" ? "India" : "Japón"})`}
              width={foto.ancho}
              height={foto.alto}
              onLoad={() => void inferir()}
              className="block h-auto w-full"
            />
            <CapaCajas
              ancho={foto.ancho}
              alto={foto.alto}
              clases={CLASES}
              reales={verReales ? foto.cajasReales : []}
              predichas={predichas}
            />
            {cargando && (
              <div className="absolute right-3 top-3 flex items-center gap-1.5 rounded-md bg-background/85 px-2 py-1 text-xs">
                <Loader2 className="size-3 animate-spin" /> Detectando…
              </div>
            )}
            <Button
              variant="secondary"
              size="icon"
              className="absolute left-2 top-1/2 -translate-y-1/2 opacity-90"
              aria-label="Foto anterior"
              onClick={() => mover(-1)}
            >
              <ChevronLeft />
            </Button>
            <Button
              variant="secondary"
              size="icon"
              className="absolute right-2 top-1/2 -translate-y-1/2 opacity-90"
              aria-label="Foto siguiente"
              onClick={() => mover(1)}
            >
              <ChevronRight />
            </Button>
          </div>

          <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
            <span>
              Foto {indice + 1} de {fotos.length} · {foto.id}
            </span>
            <span>Use las flechas del teclado para navegar</span>
          </div>

          <div className="flex gap-2 overflow-x-auto pb-1" role="list" aria-label="Miniaturas">
            {fotos.map((f, i) => (
              <button
                key={f.id}
                role="listitem"
                onClick={() => setIndice(i)}
                aria-label={`Ver foto ${i + 1}`}
                aria-current={i === indice}
                className={cn(
                  "relative size-16 shrink-0 overflow-hidden rounded-lg border-2 border-transparent opacity-70 transition hover:opacity-100 sm:size-20",
                  i === indice && "border-foreground opacity-100",
                )}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={f.url} alt="" loading="lazy" className="size-full object-cover" />
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-4">
          <Card size="sm">
            <CardHeader>
              <CardTitle>Resultado en esta foto</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3 text-sm">
              {!listo && (
                <p className="rounded-lg bg-muted p-2.5 text-xs text-muted-foreground">
                  Descargue el modelo para detectar en su dispositivo. Mientras tanto se muestra el resultado oficial del
                  estudio (TensorRT FP32).
                </p>
              )}
              <dl className="grid grid-cols-2 gap-x-3 gap-y-2">
                <dt className="text-muted-foreground">Fuente</dt>
                <dd className="text-right font-medium">{verOficial || !listo ? "Oficial (TensorRT)" : "Este dispositivo"}</dd>
                <dt className="text-muted-foreground">Confianza mínima</dt>
                <dd className="text-right font-medium tabular-nums">{UMBRAL_ESTUDIO.toFixed(2)}</dd>
                <dt className="text-muted-foreground">IoU de NMS</dt>
                <dd className="text-right font-medium tabular-nums">{IOU_NMS_ESTUDIO.toFixed(2)}</dd>
                <dt className="text-muted-foreground">Tipo de NMS</dt>
                <dd className="text-right font-medium">Por clase</dd>
                <dt className="text-muted-foreground">Detecciones</dt>
                <dd className="text-right font-medium tabular-nums">{predichas.length}</dd>
                <dt className="text-muted-foreground">Aciertos</dt>
                <dd className="text-right font-medium tabular-nums">
                  {aciertos} de {foto.cajasReales.length} daños reales
                </dd>
                {resultado && !verOficial && listo && (
                  <>
                    <dt className="text-muted-foreground">Inferencia</dt>
                    <dd className="text-right font-medium tabular-nums">{resultado.msInferencia.toFixed(0)} ms</dd>
                    <dt className="text-muted-foreground">Pre + posproceso</dt>
                    <dd className="text-right tabular-nums">{(resultado.msPre + resultado.msPos).toFixed(0)} ms</dd>
                    <dt className="text-muted-foreground">Motor</dt>
                    <dd className="flex justify-end">
                      <Badge variant="outline" className="gap-1">
                        <Cpu className="size-3" /> {resultado.backend === "webgpu" ? "WebGPU" : "WebAssembly"}
                      </Badge>
                    </dd>
                  </>
                )}
              </dl>
              {error && <p className="text-xs text-destructive">{error}</p>}
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent className="space-y-3 text-sm">
              <label className="flex items-center justify-between gap-3">
                Anotación real
                <Switch checked={verReales} onCheckedChange={setVerReales} />
              </label>
              <label className="flex items-center justify-between gap-3">
                Ver resultado oficial (TensorRT)
                <Switch checked={verOficial} onCheckedChange={setVerOficial} disabled={!listo} />
              </label>
              <LeyendaClases clases={CLASES} nombres={NOMBRES_CLASE} />
            </CardContent>
          </Card>

          <Card size="sm">
            <CardContent className="text-xs text-muted-foreground">
              Todas las fotos se analizan con la configuración del estudio: confianza ≥ {UMBRAL_ESTUDIO.toFixed(2)} y NMS con
              IoU {IOU_NMS_ESTUDIO.toFixed(2)} por clase (el mismo punto de operación de las métricas y del ECE). Los
              valores recomendados por modelo se pueden probar en la sección Cámara. Las detecciones del navegador pueden
              diferir levemente de las oficiales: el redimensionado de la imagen y el motor de cálculo no son idénticos a
              los de Ultralytics y TensorRT.
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
