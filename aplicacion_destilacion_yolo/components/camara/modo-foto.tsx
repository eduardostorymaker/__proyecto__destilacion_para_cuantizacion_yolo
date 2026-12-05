"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Aperture, Camera, Cpu, Download, ImageUp, Loader2, RotateCcw, SwitchCamera, X } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CapaCajas, LeyendaClases } from "@/components/capa-cajas";
import { AjustesDeteccion, ajustesRecomendados, type Ajustes } from "@/components/camara/ajustes-deteccion";
import { aOriginal, nms } from "@/lib/yolo";
import { COLORES_CLASE, NOMBRES_CLASE, umbralRecomendado } from "@/lib/datos";
import { detectar, obtenerSesion, type Resultado } from "@/lib/inferencia";
import type { ModeloInfo } from "@/lib/tipos";

const CLASES = ["D00", "D10", "D20", "D40"];
// Se ejecuta el modelo una vez y se guardan los candidatos anteriores al NMS (confianza ≥ 0.05). Al mover los ajustes
// se repite en pantalla el filtrado (confianza) y el NMS, sin volver a ejecutar el modelo: el resultado es el mismo
// que detectar con esos ajustes (Ultralytics también filtra por confianza antes del NMS).
const CONF_MINIMA = 0.05;

interface Foto {
  url: string; // object URL
  nombre: string;
  ancho: number;
  alto: number;
}

export function ModoFoto({ modelo, listo }: { modelo: ModeloInfo; listo: boolean }) {
  const [foto, setFoto] = useState<Foto | null>(null);
  const recomendado = ajustesRecomendados(umbralRecomendado(modelo.id));
  // Ajustes por modelo: si el usuario los mueve, se recuerdan para ese modelo
  const [ajustesPorModelo, setAjustesPorModelo] = useState<Record<string, Ajustes>>({});
  const ajustes = ajustesPorModelo[modelo.id] ?? recomendado;
  const setAjustes = (a: Ajustes) => setAjustesPorModelo((x) => ({ ...x, [modelo.id]: a }));
  const conf = ajustes.conf;
  const [salida, setSalida] = useState<{ clave: string; r?: Resultado; error?: string } | null>(null);
  const [visor, setVisor] = useState(false); // vista previa de la cámara para tomar la foto
  const [frontal, setFrontal] = useState(false);
  const [errorCamara, setErrorCamara] = useState<string | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const flujoRef = useRef<MediaStream | null>(null);
  const entradaRef = useRef<HTMLInputElement>(null);
  const pedida = useRef<string | null>(null);

  const clave = foto ? `${foto.url}|${modelo.id}` : "";

  const cerrarVisor = useCallback(() => {
    flujoRef.current?.getTracks().forEach((t) => t.stop());
    flujoRef.current = null;
    setVisor(false);
  }, []);

  useEffect(
    () => () => {
      flujoRef.current?.getTracks().forEach((t) => t.stop());
    },
    [],
  );
  // Liberar la imagen anterior al reemplazarla
  useEffect(() => {
    const url = foto?.url;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [foto?.url]);

  const usarArchivo = (archivo: Blob, nombre: string) => {
    const url = URL.createObjectURL(archivo);
    const img = new Image();
    img.onload = () => setFoto({ url, nombre, ancho: img.naturalWidth, alto: img.naturalHeight });
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setErrorCamara("No se pudo leer la imagen.");
    };
    img.src = url;
  };

  const abrirVisor = async (camaraFrontal = frontal) => {
    setErrorCamara(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorCamara("La cámara requiere una conexión segura (HTTPS). Puede subir una imagen en su lugar.");
      return;
    }
    try {
      flujoRef.current?.getTracks().forEach((t) => t.stop());
      const flujo = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: camaraFrontal ? "user" : "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
      flujoRef.current = flujo;
      setVisor(true);
      requestAnimationFrame(() => {
        const v = videoRef.current;
        if (v) {
          v.srcObject = flujo;
          void v.play();
        }
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorCamara(/Permission|NotAllowed/i.test(msg) ? "Permiso de cámara denegado." : msg);
    }
  };

  const disparar = () => {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    // El visor se cierra cuando la captura está lista, para no mostrar un instante la foto anterior
    c.toBlob(
      (b) => {
        if (b) usarArchivo(b, `foto-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jpg`);
        cerrarVisor();
      },
      "image/jpeg",
      0.92,
    );
  };

  // Detección en el dispositivo cuando hay foto y el modelo está listo (una vez por foto y modelo)
  const inferir = useCallback(async () => {
    const img = imgRef.current;
    if (!listo || !img || !img.complete || img.naturalWidth === 0 || pedida.current === clave) return;
    pedida.current = clave;
    try {
      const s = await obtenerSesion(modelo);
      const r = await detectar(s, img, CONF_MINIMA);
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
  const detectando = !!foto && listo && !resultado && !error;
  const visibles = resultado
    ? aOriginal(
        nms(
          resultado.candidatos.filter((d) => d[1] >= ajustes.conf),
          { iou: ajustes.iou, agnostico: ajustes.agnostico },
        ),
        resultado.letterbox,
      )
    : [];

  const descargarAnotada = () => {
    const img = imgRef.current;
    if (!img || !foto) return;
    const c = document.createElement("canvas");
    c.width = foto.ancho;
    c.height = foto.alto;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(img, 0, 0);
    const g = Math.max(foto.ancho, foto.alto) / 260;
    const letra = Math.max(foto.ancho, foto.alto) / 42;
    ctx.font = `600 ${letra}px system-ui, sans-serif`;
    for (const [cl, s, x1, y1, x2, y2] of visibles) {
      const color = COLORES_CLASE[cl % COLORES_CLASE.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = g * 1.4;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const t = `${CLASES[cl]} ${s.toFixed(2)}`;
      const ty = y1 - letra * 1.25 < 0 ? y1 : y1 - letra * 1.25;
      ctx.fillStyle = color;
      ctx.fillRect(x1, ty, ctx.measureText(t).width + letra * 0.5, letra * 1.25);
      ctx.fillStyle = "#fff";
      ctx.fillText(t, x1 + letra * 0.25, ty + letra * 0.95);
    }
    c.toBlob((b) => {
      if (!b) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(b);
      a.download = foto.nombre.replace(/\.[^.]+$/, "") + "-detecciones.jpg";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, "image/jpeg", 0.92);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
      <div className="space-y-3">
        <input
          ref={entradaRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) usarArchivo(f, f.name);
            e.target.value = "";
          }}
        />

        {visor ? (
          <div className="relative aspect-[4/3] overflow-hidden rounded-xl border bg-black sm:aspect-video">
            <video ref={videoRef} playsInline muted className="absolute inset-0 size-full object-contain" />
            <div className="absolute inset-x-0 bottom-0 flex items-center justify-center gap-3 bg-gradient-to-t from-black/70 to-transparent p-4">
              <Button variant="secondary" size="icon" aria-label="Cancelar" onClick={cerrarVisor}>
                <X />
              </Button>
              <Button size="lg" className="rounded-full px-5" onClick={disparar}>
                <Aperture /> Tomar foto
              </Button>
              <Button
                variant="secondary"
                size="icon"
                aria-label="Cambiar de cámara"
                onClick={() => {
                  const nueva = !frontal;
                  setFrontal(nueva);
                  void abrirVisor(nueva);
                }}
              >
                <SwitchCamera />
              </Button>
            </div>
          </div>
        ) : foto ? (
          <div className="relative overflow-hidden rounded-xl border bg-muted">
            {/* eslint-disable-next-line @next/next/no-img-element -- la inferencia necesita el elemento <img> original */}
            <img
              ref={imgRef}
              key={foto.url}
              src={foto.url}
              alt={`Imagen analizada: ${foto.nombre}`}
              onLoad={() => void inferir()}
              className="block h-auto w-full"
            />
            <CapaCajas ancho={foto.ancho} alto={foto.alto} clases={CLASES} predichas={visibles} />
            {detectando && (
              <div className="absolute right-3 top-3 flex items-center gap-1.5 rounded-md bg-background/85 px-2 py-1 text-xs">
                <Loader2 className="size-3 animate-spin" /> Detectando…
              </div>
            )}
          </div>
        ) : (
          <div className="flex aspect-[4/3] flex-col items-center justify-center gap-4 rounded-xl border border-dashed p-6 text-center sm:aspect-video">
            <ImageUp className="size-8 text-muted-foreground" />
            <p className="max-w-sm text-sm text-muted-foreground">
              Tome una foto del pavimento o suba una imagen. La detección se ejecuta en su dispositivo.
            </p>
            <div className="flex flex-wrap justify-center gap-2">
              <Button onClick={() => void abrirVisor()}>
                <Camera /> Tomar foto
              </Button>
              <Button variant="outline" onClick={() => entradaRef.current?.click()}>
                <ImageUp /> Subir imagen
              </Button>
            </div>
          </div>
        )}

        {foto && !visor && (
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => void abrirVisor()}>
              <Camera /> Otra foto
            </Button>
            <Button variant="outline" size="sm" onClick={() => entradaRef.current?.click()}>
              <ImageUp /> Subir otra imagen
            </Button>
            <Button variant="ghost" size="sm" onClick={descargarAnotada} disabled={!resultado}>
              <Download /> Descargar con detecciones
            </Button>
            <Button variant="ghost" size="sm" onClick={() => setFoto(null)}>
              <RotateCcw /> Quitar
            </Button>
          </div>
        )}
      </div>

      <div className="space-y-4">
        <Card size="sm">
          <CardHeader>
            <CardTitle>Resultado</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            {!listo && (
              <p className="rounded-lg bg-muted p-2.5 text-xs text-muted-foreground">
                Descargue el modelo elegido para analizar fotos.
              </p>
            )}
            <AjustesDeteccion valor={ajustes} onCambio={setAjustes} recomendado={recomendado} />
            {resultado && (
              <dl className="grid grid-cols-2 gap-y-1.5">
                <dt className="text-muted-foreground">Daños detectados</dt>
                <dd className="text-right font-medium tabular-nums">{visibles.length}</dd>
                <dt className="text-muted-foreground">Inferencia</dt>
                <dd className="text-right tabular-nums">{resultado.msInferencia.toFixed(0)} ms</dd>
                <dt className="text-muted-foreground">Motor</dt>
                <dd className="flex justify-end">
                  <Badge variant="outline" className="gap-1">
                    <Cpu className="size-3" /> {resultado.backend === "webgpu" ? "WebGPU" : "WebAssembly"}
                  </Badge>
                </dd>
              </dl>
            )}
            {visibles.length > 0 && (
              <ul className="space-y-1 border-t pt-3">
                {[...visibles]
                  .sort((a, b) => b[1] - a[1])
                  .map(([c, s], i) => (
                    <li key={i} className="flex items-center justify-between gap-2 text-xs">
                      <span className="flex items-center gap-1.5">
                        <span className="size-2 rounded-sm" style={{ background: COLORES_CLASE[c] }} aria-hidden />
                        <span className="font-medium">{CLASES[c]}</span> {NOMBRES_CLASE[CLASES[c]]}
                      </span>
                      <span className="tabular-nums text-muted-foreground">{s.toFixed(2)}</span>
                    </li>
                  ))}
              </ul>
            )}
            {resultado && visibles.length === 0 && (
              <p className="text-xs text-muted-foreground">Sin daños con confianza ≥ {conf.toFixed(2)}.</p>
            )}
            <LeyendaClases clases={CLASES} nombres={NOMBRES_CLASE} conReales={false} />
          </CardContent>
        </Card>
        {(error || errorCamara) && (
          <Alert variant="destructive">
            <AlertTitle>{error ? "No se pudo analizar la imagen" : "No se pudo usar la cámara"}</AlertTitle>
            <AlertDescription>{error ?? errorCamara}</AlertDescription>
          </Alert>
        )}
        <p className="text-xs text-muted-foreground">
          Las imágenes no se suben a ningún servidor: se analizan en el navegador. Funciona mejor con fotos del pavimento
          tomadas a varios metros, como las de RDD2022.
        </p>
      </div>
    </div>
  );
}
