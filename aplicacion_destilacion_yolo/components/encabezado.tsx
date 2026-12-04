"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import { Camera, Database, Images, LayoutDashboard, Moon, ScanSearch, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useEstadosModelos } from "@/lib/almacen-modelos";
import { cn } from "@/lib/utils";

const ENLACES = [
  { href: "/", etiqueta: "Resumen", icono: LayoutDashboard },
  { href: "/galeria", etiqueta: "Galería", icono: Images },
  { href: "/camara", etiqueta: "Cámara", icono: Camera },
  { href: "/modelos", etiqueta: "Modelos", icono: Database },
];

export function Encabezado() {
  const ruta = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  const estados = useEstadosModelos();
  const listos = Object.values(estados).filter((e) => e.tipo === "listo").length;

  return (
    <header className="sticky top-0 z-40 border-b bg-background/75 backdrop-blur-md supports-[backdrop-filter]:bg-background/60">
      <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="grid size-7 place-items-center rounded-md bg-primary text-primary-foreground shadow-[0_0_16px_-2px_var(--color-primary)]">
            <ScanSearch className="size-4" aria-hidden />
          </span>
          <span className="hidden sm:inline">Daños viales · YOLO11n</span>
          <span className="sm:hidden">YOLO11n</span>
        </Link>
        <nav className="ml-auto flex min-w-0 items-center gap-1 overflow-x-auto" aria-label="Secciones">
          {ENLACES.map(({ href, etiqueta, icono: Icono }) => {
            const activo = href === "/" ? ruta === "/" : ruta.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                aria-current={activo ? "page" : undefined}
                className={cn(
                  "flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground",
                  activo && "bg-primary/10 font-medium text-primary hover:bg-primary/15 hover:text-primary",
                )}
              >
                <Icono className="size-4" aria-hidden />
                <span className="hidden md:inline">{etiqueta}</span>
                {href === "/modelos" && listos > 0 && (
                  <span className="rounded-full bg-primary px-1.5 font-mono text-[10px] font-semibold leading-4 text-primary-foreground">
                    {listos}
                  </span>
                )}
                <span className="sr-only md:hidden">{etiqueta}</span>
              </Link>
            );
          })}
        </nav>
        <Button
          variant="ghost"
          size="icon"
          aria-label="Cambiar tema"
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
        >
          <Sun className="hidden size-4 dark:block" />
          <Moon className="size-4 dark:hidden" />
        </Button>
      </div>
    </header>
  );
}
