"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Cpu, SwitchCamera } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { LeyendaClases } from "@/components/capa-cajas";
import { AjustesDeteccion, ajustesRecomendados, type Ajustes } from "@/components/camara/ajustes-deteccion";
import { COLORES_CLASE, NOMBRES_CLASE, umbralRecomendado } from "@/lib/datos";
import { detectar, obtenerSesion, type Sesion } from "@/lib/inferencia";
import type { CajaPred, ModeloInfo } from "@/lib/tipos";

const CLASES = ["D00", "D10", "D20", "D40"];

/** Dibuja las detecciones sobre el canvas superpuesto, ajustadas a cómo se muestra el video (object-contain). */
function dibujar(canvas: HTMLCanvasElement, video: HTMLVideoElement, dets: CajaPred[]) {
  const rect = video.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  const esc = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
  const ox = (rect.width - video.videoWidth * esc) / 2;
  const oy = (rect.height - video.videoHeight * esc) / 2;
  ctx.lineWidth = 2.5;
  ctx.font = "600 13px var(--font-geist-sans), system-ui, sans-serif";
  // De menor a mayor confianza: la etiqueta de la detección más confiable queda encima
  for (const [c, s, x1, y1, x2, y2] of [...dets].sort((a, b) => a[1] - b[1])) {
    const color = COLORES_CLASE[c % COLORES_CLASE.length];
    const x = ox + x1 * esc;
    const y = oy + y1 * esc;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, (x2 - x1) * esc, (y2 - y1) * esc);
    const texto = `${CLASES[c]} ${s.toFixed(2)}`;
    const w = ctx.measureText(texto).width + 8;
    const ty = y - 18 < 0 ? y : y - 18;
    ctx.fillStyle = color;
    ctx.fillRect(x, ty, w, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(texto, x + 4, ty + 13);
  }
}

/**
 * Detección en tiempo real sobre el video de la cámara.
 * `autoIniciar`: al montarse con otro modelo mientras la cámara estaba encendida, vuelve a encenderla.
 */
export function ModoVideo({
  modelo,
  listo,
  autoIniciar,
  onActiva,
}: {
  modelo: ModeloInfo;
  listo: boolean;
  autoIniciar: boolean;
  onActiva: (activa: boolean) => void;
}) {
  const recomendado = ajustesRecomendados(umbralRecomendado(modelo.id));
  const [ajustes, setAjustes] = useState<Ajustes>(recomendado);
  const [activa, setActiva] = useState(false);
  const [frontal, setFrontal] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [medidas, setMedidas] = useState<{ fps: number; ms: number; n: number; backend: string } | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const flujoRef = useRef<MediaStream | null>(null);
  const corriendo = useRef(false);
  const ajustesRef = useRef(ajustes);
  useEffect(() => {
    ajustesRef.current = ajustes;
  }, [ajustes]);

  const detener = useCallback(() => {
    corriendo.current = false;
    flujoRef.current?.getTracks().forEach((t) => t.stop());
    flujoRef.current = null;
    setActiva(false);
    onActiva(false);
    const c = canvasRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }, [onActiva]);

  // Al desmontar (cambio de modo o de modelo) se apaga la cámara, sin avisar al padre: así sabe que estaba encendida
  useEffect(
    () => () => {
      corriendo.current = false;
      flujoRef.current?.getTracks().forEach((t) => t.stop());
    },
    [],
  );

  const iniciar = useCallback(
    async (camaraFrontal = frontal) => {
      setError(null);
      if (!navigator.mediaDevices?.getUserMedia) {
        setError("La cámara requiere una conexión segura (HTTPS) y un navegador compatible.");
        return;
      }
      let sesion: Sesion;
      try {
        sesion = await obtenerSesion(modelo);
        const flujo = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: camaraFrontal ? "user" : "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        });
        flujoRef.current = flujo;
        const video = videoRef.current!;
        video.srcObject = flujo;
        await video.play();
      } catch (e) {
        detener();
        const msg = e instanceof Error ? e.message : String(e);
        setError(/Permission|NotAllowed/i.test(msg) ? "Permiso de cámara denegado." : msg);
        return;
      }
      setActiva(true);
      onActiva(true);
      corriendo.current = true;
      let ema = 0;
      let previo = performance.now();
      while (corriendo.current) {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.readyState < 2) {
          await new Promise((r) => requestAnimationFrame(r));
          continue;
        }
        try {
          const a = ajustesRef.current;
          const r = await detectar(sesion, video, a.conf, { iou: a.iou, agnostico: a.agnostico });
          if (!corriendo.current) break;
          dibujar(canvas, video, r.detecciones);
          const ahora = performance.now();
          const fps = 1000 / (ahora - previo);
          previo = ahora;
          ema = ema ? 0.85 * ema + 0.15 * fps : fps;
          setMedidas({ fps: ema, ms: r.msInferencia, n: r.detecciones.length, backend: r.backend });
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e));
          detener();
        }
        await new Promise((r) => requestAnimationFrame(r));
      }
    },
    [modelo, frontal, detener, onActiva],
  );

  // Reencender tras cambiar de modelo, si la cámara estaba encendida
  const iniciado = useRef(false);
  useEffect(() => {
    if (autoIniciar && listo && !iniciado.current) {
      iniciado.current = true;
      const t = setTimeout(() => void iniciar(), 0);
      return () => clearTimeout(t);
    }
  }, [autoIniciar, listo, iniciar]);

  const cambiarCamara = () => {
    const estaba = corriendo.current;
    const nueva = !frontal;
    setFrontal(nueva);
    if (estaba) {
      detener();
      setTimeout(() => void iniciar(nueva), 0);
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
      <div className="relative aspect-[4/3] overflow-hidden rounded-xl border bg-black sm:aspect-video">
        <video ref={videoRef} playsInline muted className="absolute inset-0 size-full object-contain" />
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 size-full" aria-hidden />
        {!activa && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center text-sm text-white/80">
            <Camera className="size-8" />
            {listo ? "Pulse «Iniciar cámara» para empezar" : "Descargue el modelo elegido para usar la cámara"}
          </div>
        )}
        {activa && medidas && (
          <div className="absolute left-3 top-3 flex gap-1.5">
            <Badge className="bg-black/70 tabular-nums text-white">{medidas.fps.toFixed(1)} FPS</Badge>
            <Badge className="bg-black/70 tabular-nums text-white">{medidas.n} daños</Badge>
          </div>
        )}
      </div>

      <div className="space-y-4">
        <Card size="sm">
          <CardContent className="space-y-4 text-sm">
            <div className="flex flex-wrap gap-2">
              {activa ? (
                <Button variant="outline" onClick={detener}>
                  <CameraOff /> Detener
                </Button>
              ) : (
                <Button onClick={() => void iniciar()} disabled={!listo}>
                  <Camera /> Iniciar cámara
                </Button>
              )}
              <Button variant="ghost" onClick={cambiarCamara} aria-label="Cambiar de cámara">
                <SwitchCamera /> {frontal ? "Frontal" : "Trasera"}
              </Button>
            </div>
            <AjustesDeteccion valor={ajustes} onCambio={setAjustes} recomendado={recomendado} />
            {medidas && (
              <dl className="grid grid-cols-2 gap-y-1.5">
                <dt className="text-muted-foreground">Inferencia</dt>
                <dd className="text-right tabular-nums">{medidas.ms.toFixed(0)} ms</dd>
                <dt className="text-muted-foreground">Motor</dt>
                <dd className="flex justify-end">
                  <Badge variant="outline" className="gap-1">
                    <Cpu className="size-3" /> {medidas.backend === "webgpu" ? "WebGPU" : "WebAssembly"}
                  </Badge>
                </dd>
              </dl>
            )}
            <LeyendaClases clases={CLASES} nombres={NOMBRES_CLASE} conReales={false} />
          </CardContent>
        </Card>
        {error && (
          <Alert variant="destructive">
            <AlertTitle>No se pudo usar la cámara</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <p className="text-xs text-muted-foreground">
          Los FPS dependen de su dispositivo. En una PC con WebGPU se esperan decenas de FPS; en un celular, unos pocos.
          Las velocidades del estudio (TensorRT y OpenVINO) están en el Resumen.
        </p>
      </div>
    </div>
  );
}
