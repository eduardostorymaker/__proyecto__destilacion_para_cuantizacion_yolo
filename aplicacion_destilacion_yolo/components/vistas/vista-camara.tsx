"use client";

import { useCallback, useState } from "react";
import { Image as IconoImagen, Video } from "lucide-react";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ModoFoto } from "@/components/camara/modo-foto";
import { ModoVideo } from "@/components/camara/modo-video";
import { SelectorModelo } from "@/components/selector-modelo";
import { useEstadosModelos } from "@/lib/almacen-modelos";
import { DATASETS, MODELOS } from "@/lib/datos";
import type { Dataset } from "@/lib/tipos";

type Modo = "video" | "foto";

export function VistaCamara() {
  const [modo, setModo] = useState<Modo>("video");
  const [dataset, setDataset] = useState<Dataset>("japan");
  const [modeloId, setModeloId] = useState("japan-student_kd_s0");
  // Si la cámara de video estaba encendida al cambiar de modelo, el nuevo modo de video la vuelve a encender
  const [videoActiva, setVideoActiva] = useState(false);
  const estados = useEstadosModelos();
  const modelo = MODELOS.find((m) => m.id === modeloId)!;
  const listo = estados[modelo.id]?.tipo === "listo";
  const onActiva = useCallback((a: boolean) => setVideoActiva(a), []);

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <span className="etiqueta-seccion">Tiempo real · ONNX Runtime Web</span>
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Cámara</h1>
        <p className="max-w-2xl text-sm text-muted-foreground">
          Detecte daños viales con la cámara de su dispositivo, en video en tiempo real o en fotografías (tomadas en el
          momento o subidas). Los modelos se entrenaron con fotos de calles tomadas desde un vehículo (RDD2022).
        </p>
      </div>

      <Tabs
        value={modo}
        onValueChange={(v) => {
          setVideoActiva(false);
          setModo(v as Modo);
        }}
      >
        <TabsList>
          <TabsTrigger value="video">
            <Video /> Video
          </TabsTrigger>
          <TabsTrigger value="foto">
            <IconoImagen /> Fotografía
          </TabsTrigger>
        </TabsList>
      </Tabs>

      <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center">
        <Tabs
          value={dataset}
          onValueChange={(v) => {
            setDataset(v as Dataset);
            setModeloId(`${v}-${modelo.modelo}`);
          }}
        >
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

      {modo === "video" ? (
        <ModoVideo key={modelo.id} modelo={modelo} listo={listo} autoIniciar={videoActiva} onActiva={onActiva} />
      ) : (
        <ModoFoto modelo={modelo} listo={listo} />
      )}
    </div>
  );
}
