import { COLORES_CLASE } from "@/lib/datos";
import type { CajaPred, CajaReal } from "@/lib/tipos";

/** Capa SVG sobre una imagen: cajas reales (discontinuas) y detecciones (continuas, con clase y confianza). */
export function CapaCajas({
  ancho,
  alto,
  clases,
  reales = [],
  predichas = [],
}: {
  ancho: number;
  alto: number;
  clases: string[];
  reales?: CajaReal[];
  predichas?: CajaPred[];
}) {
  const grosor = Math.max(ancho, alto) / 260;
  const letra = Math.max(ancho, alto) / 42;
  return (
    <svg
      viewBox={`0 0 ${ancho} ${alto}`}
      className="pointer-events-none absolute inset-0 size-full"
      preserveAspectRatio="none"
      aria-hidden
    >
      {reales.map(([c, x1, y1, x2, y2], i) => (
        <rect
          key={`r${i}`}
          x={x1}
          y={y1}
          width={x2 - x1}
          height={y2 - y1}
          fill="none"
          stroke="white"
          strokeWidth={grosor}
          strokeDasharray={`${grosor * 3} ${grosor * 2}`}
          opacity={0.9}
          style={{ filter: `drop-shadow(0 0 ${grosor}px rgba(0,0,0,.8))` }}
          data-clase={clases[c]}
        />
      ))}
      {/* De menor a mayor confianza: la etiqueta de la detección más confiable queda encima */}
      {[...predichas].sort((a, b) => a[1] - b[1]).map(([c, s, x1, y1, x2, y2], i) => {
        const color = COLORES_CLASE[c % COLORES_CLASE.length];
        const texto = `${clases[c]} ${s.toFixed(2)}`;
        const anchoTexto = texto.length * letra * 0.56 + letra * 0.5;
        const yTexto = y1 - letra * 1.25 < 0 ? y1 : y1 - letra * 1.25;
        return (
          <g key={`p${i}`}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={grosor * 1.4} />
            <rect x={x1} y={yTexto} width={anchoTexto} height={letra * 1.25} fill={color} />
            <text x={x1 + letra * 0.25} y={yTexto + letra * 0.95} fontSize={letra} fill="white" fontWeight={600}>
              {texto}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Leyenda de clases (color + código + nombre), para que la identidad nunca dependa solo del color. */
export function LeyendaClases({
  clases,
  nombres,
  conReales = true,
}: {
  clases: string[];
  nombres: Record<string, string>;
  conReales?: boolean;
}) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {clases.map((c, i) => (
        <li key={c} className="flex items-center gap-1.5">
          <span className="size-2.5 rounded-sm" style={{ background: COLORES_CLASE[i] }} aria-hidden />
          <span className="font-medium text-foreground">{c}</span> {nombres[c]}
        </li>
      ))}
      {conReales && (
        <li className="flex items-center gap-1.5">
          <span className="h-0 w-4 border-t-2 border-dashed border-foreground/70" aria-hidden /> Anotación real
        </li>
      )}
    </ul>
  );
}
