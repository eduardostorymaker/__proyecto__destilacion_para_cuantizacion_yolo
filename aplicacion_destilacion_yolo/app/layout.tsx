import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Proveedores } from "@/components/proveedores";
import { Encabezado } from "@/components/encabezado";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Daños viales · YOLO11n destilado y cuantizado",
  description:
    "Resultados y demostración de los alumnos YOLO11n (base y destilados) para detectar daños viales en RDD2022 India y Japón.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#252525" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="es" suppressHydrationWarning className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <Proveedores>
          <Encabezado />
          <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-10">{children}</main>
          <footer className="border-t">
            <div className="mx-auto flex max-w-6xl flex-col gap-1 px-4 py-6 text-xs text-muted-foreground sm:px-6">
              <p>
                Imágenes y anotaciones: RDD2022 (Arya <em>et al.</em>, <em>Geosci. Data J.</em>, 2024). Modelos: YOLO11n
                (Ultralytics) entrenados con y sin destilación CWD.
              </p>
              <p>La inferencia se ejecuta en su dispositivo: ninguna imagen ni fotograma sale del navegador.</p>
            </div>
          </footer>
        </Proveedores>
      </body>
    </html>
  );
}
