"use client";

import { Award, CheckCircle2 } from "lucide-react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { AccionModelo } from "@/components/estado-modelo";
import { useEstadosModelos } from "@/lib/almacen-modelos";
import { MEJORES, MODELOS, modelosDe } from "@/lib/datos";
import type { Dataset, ModeloInfo } from "@/lib/tipos";

/** mAP@0.5 y mAP@0.5:0.95 oficiales del modelo (TensorRT FP32, conjunto de prueba). */
export function textoMap(m: ModeloInfo) {
  return `mAP50 ${m.metricas.mAP50.toFixed(3)} · mAP50-95 ${m.metricas.mAP50_95.toFixed(3)}`;
}

/** Selector de uno de los 6 alumnos de un dataset, con su mAP, su estado de descarga y la acción para descargarlo. */
export function SelectorModelo({
  dataset,
  valor,
  onCambio,
}: {
  dataset: Dataset;
  valor: string;
  onCambio: (id: string) => void;
}) {
  const estados = useEstadosModelos();
  const opciones = modelosDe(dataset);
  const items = opciones.map((m) => ({ value: m.id, label: `${m.nombre} — ${textoMap(m)}` }));
  const actual = MODELOS.find((m) => m.id === valor);

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2">
      <Select items={items} value={valor} onValueChange={(v) => v && onCambio(String(v))}>
        <SelectTrigger className="h-auto min-h-8 min-w-0 max-w-full sm:min-w-80" aria-label="Modelo">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {opciones.map((m) => (
            <SelectItem key={m.id} value={m.id}>
              <span className="flex items-start gap-2 py-0.5">
                <span
                  className="mt-1.5 size-2 shrink-0 rounded-full"
                  style={{ background: m.grupo === "kd" ? "var(--color-grupo-kd)" : "var(--color-grupo-base)" }}
                  aria-hidden
                />
                <span className="flex flex-col">
                  <span className="flex items-center gap-1.5">
                    {m.nombre}
                    {MEJORES.has(m.id) && (
                      <span className="inline-flex items-center gap-0.5 rounded-sm bg-primary/15 px-1 text-[10px] font-medium text-primary">
                        <Award className="size-3" /> mejor semilla
                      </span>
                    )}
                    {estados[m.id]?.tipo === "listo" && (
                      <CheckCircle2 className="size-3.5 text-muted-foreground" aria-label="descargado" />
                    )}
                  </span>
                  <span className="text-xs tabular-nums text-muted-foreground">{textoMap(m)}</span>
                </span>
              </span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {actual && estados[actual.id]?.tipo !== "listo" && (
        <AccionModelo modelo={actual} estado={estados[actual.id]} compacto />
      )}
    </div>
  );
}
