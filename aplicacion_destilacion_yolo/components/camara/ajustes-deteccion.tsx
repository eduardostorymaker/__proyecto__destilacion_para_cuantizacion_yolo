"use client";

import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";

export interface Ajustes {
  conf: number; // umbral de confianza: qué detecciones se muestran
  iou: number; // IoU de NMS: desde qué superposición dos cajas de la misma clase son el mismo daño
  agnostico: boolean; // NMS entre clases: también suprime cajas superpuestas de otra clase
}

function Deslizador({
  etiqueta,
  ayuda,
  valor,
  min,
  max,
  onCambio,
}: {
  etiqueta: string;
  ayuda: string;
  valor: number;
  min: number;
  max: number;
  onCambio: (v: number) => void;
}) {
  return (
    <label className="block space-y-1">
      <span className="flex justify-between">
        {etiqueta} <span className="tabular-nums text-muted-foreground">{valor.toFixed(2)}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={0.01}
        value={valor}
        onChange={(e) => onCambio(Number(e.target.value))}
        className="w-full accent-[var(--color-primary)]"
      />
      <span className="block text-[11px] leading-snug text-muted-foreground">{ayuda}</span>
    </label>
  );
}

/** Confianza, IoU de NMS y NMS entre clases, con los valores recomendados del modelo (F2 en validación). */
export function AjustesDeteccion({
  valor,
  onCambio,
  recomendado,
}: {
  valor: Ajustes;
  onCambio: (a: Ajustes) => void;
  recomendado: Ajustes;
}) {
  const iguales =
    Math.abs(valor.conf - recomendado.conf) < 1e-9 &&
    Math.abs(valor.iou - recomendado.iou) < 1e-9 &&
    valor.agnostico === recomendado.agnostico;
  return (
    <div className="space-y-3">
      <Deslizador
        etiqueta="Confianza mínima"
        ayuda="Oculta las detecciones con menor confianza."
        valor={valor.conf}
        min={0.05}
        max={0.9}
        onCambio={(conf) => onCambio({ ...valor, conf })}
      />
      <Deslizador
        etiqueta="IoU de NMS"
        ayuda="Cajas de la misma clase que se superponen al menos esto se fusionan. Más bajo: menos duplicados."
        valor={valor.iou}
        min={0.3}
        max={0.9}
        onCambio={(iou) => onCambio({ ...valor, iou })}
      />
      <label className="flex items-center justify-between gap-3">
        <span>
          NMS entre clases
          <span className="block text-[11px] text-muted-foreground">Un mismo daño no aparece con dos clases.</span>
        </span>
        <Switch checked={valor.agnostico} onCheckedChange={(agnostico) => onCambio({ ...valor, agnostico })} />
      </label>
      <div className="flex items-center justify-between gap-2 rounded-lg bg-primary/[0.07] px-2.5 py-2 text-xs">
        <span className="text-muted-foreground">
          Recomendado (F2 en validación): confianza{" "}
          <span className="tabular-nums font-medium text-primary">{recomendado.conf.toFixed(2)}</span> · NMS{" "}
          <span className="tabular-nums font-medium text-primary">{recomendado.iou.toFixed(2)}</span>
          {recomendado.agnostico ? " entre clases" : " por clase"}
        </span>
        {!iguales && (
          <Button variant="ghost" size="xs" onClick={() => onCambio(recomendado)}>
            <RotateCcw /> Usar
          </Button>
        )}
      </div>
    </div>
  );
}

export function ajustesRecomendados(r: { umbral: number; iouNms: number; agnostico: boolean }): Ajustes {
  return { conf: r.umbral, iou: r.iouNms, agnostico: r.agnostico };
}
