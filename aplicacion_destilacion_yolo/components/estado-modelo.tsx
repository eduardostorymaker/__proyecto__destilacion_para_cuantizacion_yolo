"use client";

import { CheckCircle2, CircleAlert, Download, Loader2, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { borrarModelo, descargarModelo, type Estado } from "@/lib/almacen-modelos";
import { formatoMB } from "@/lib/datos";
import type { ModeloInfo } from "@/lib/tipos";

export function InsigniaEstado({ estado }: { estado: Estado }) {
  switch (estado.tipo) {
    case "listo":
      return (
        <Badge variant="secondary" className="gap-1">
          <CheckCircle2 className="size-3" /> Descargado y verificado
        </Badge>
      );
    case "descargando":
      return <Badge variant="outline">Descargando {Math.round(estado.progreso * 100)} %</Badge>;
    case "verificando":
      return <Badge variant="outline">Verificando huella…</Badge>;
    case "error":
      return (
        <Badge variant="destructive" className="gap-1">
          <CircleAlert className="size-3" /> Error
        </Badge>
      );
    case "no-descargado":
      return <Badge variant="outline">No descargado</Badge>;
    default:
      return <Badge variant="outline">…</Badge>;
  }
}

/** Botón de acción según el estado: descargar, progreso, borrar o reintentar. */
export function AccionModelo({ modelo, estado, compacto = false }: { modelo: ModeloInfo; estado: Estado; compacto?: boolean }) {
  if (estado.tipo === "descargando" || estado.tipo === "verificando") {
    const v = estado.tipo === "descargando" ? Math.round(estado.progreso * 100) : 100;
    return (
      <div className="flex min-w-32 items-center gap-2" aria-live="polite">
        <Loader2 className="size-4 animate-spin text-muted-foreground" />
        <Progress value={v} className="flex-1" aria-label={`Descarga de ${modelo.nombre}`} />
      </div>
    );
  }
  if (estado.tipo === "listo") {
    return (
      <Button variant="ghost" size={compacto ? "sm" : "default"} onClick={() => void borrarModelo(modelo)}>
        <Trash2 /> Borrar
      </Button>
    );
  }
  return (
    <Button
      variant={estado.tipo === "error" ? "outline" : "default"}
      size={compacto ? "sm" : "default"}
      disabled={estado.tipo === "desconocido"}
      onClick={() => void descargarModelo(modelo)}
    >
      <Download /> {estado.tipo === "error" ? "Reintentar" : `Descargar (${formatoMB(modelo.bytes)})`}
    </Button>
  );
}
