"use client";

import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

/** Umbral de confianza mínimo de las detecciones que se muestran, con el valor recomendado del modelo. */
export function DeslizadorConfianza({
  valor,
  onCambio,
  recomendado,
}: {
  valor: number;
  onCambio: (v: number) => void;
  recomendado?: number;
}) {
  const esRecomendado = recomendado != null && Math.abs(valor - recomendado) < 1e-9;
  return (
    <div className="space-y-1.5">
      <label className="block space-y-1.5">
        <span className="flex justify-between">
          Confianza mínima <span className="tabular-nums text-muted-foreground">{valor.toFixed(2)}</span>
        </span>
        <input
          type="range"
          min={0.05}
          max={0.9}
          step={0.01}
          value={valor}
          onChange={(e) => onCambio(Number(e.target.value))}
          className="w-full accent-[var(--color-primary)]"
        />
      </label>
      {recomendado != null && (
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>
            Recomendado para este modelo:{" "}
            <span className="tabular-nums font-medium text-primary">{recomendado.toFixed(2)}</span>{" "}
            <span className="whitespace-nowrap">(F2 en validación)</span>
          </span>
          {!esRecomendado && (
            <Button variant="ghost" size="xs" onClick={() => onCambio(recomendado)}>
              <RotateCcw /> Usar
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
