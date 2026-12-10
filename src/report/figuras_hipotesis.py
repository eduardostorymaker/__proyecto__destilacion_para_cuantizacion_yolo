"""Figuras de las hipótesis (D7) para la presentación final, India y Japón.

Solo lee resultados ya calculados (no recalcula estadística):
  1. bosque_hipotesis:       D observado con su IC (95 %; H5: 90 %) y D de cada semilla, por hipótesis y dataset.
  2. bootstrap_confirmatorias: distribución bootstrap de las 5 confirmatorias, con D observado, 0, IC y p de Holm.
  3. descomposicion_h2:      H2 = H1 + H3 (ventaja del KD cuantizado = ventaja en FP32 + menor pérdida).
  4. perdida_por_semilla:    pérdida de mAP@0.5 (FP32 − INT8) de base y KD, emparejados por semilla (P3).
  5. ece_por_semilla:        ECE en FP32, PTQ INT8 y QAT INT8 de cada alumno (P4).
Configuración en configs/figuras_hipotesis.yaml.

Uso: python -m src.report.figuras_hipotesis
"""

from __future__ import annotations

import re

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.utils.config import cargar_yaml, resolver_ruta  # noqa: E402
from src.utils.dataset import ruta_config  # noqa: E402

CFG = cargar_yaml("configs/figuras_hipotesis.yaml")
COL = CFG["colores"]
TINTA, TINTA2, REJILLA, EJE = "#1f1f1e", "#52514e", "#e4e3df", "#b5b4ae"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": EJE, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
                     "ytick.color": TINTA2})


def guardar(fig, nombre: str) -> None:
    salida = resolver_ruta(CFG["salida"])
    salida.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):                    # PDF vectorial para el paper
        fig.savefig(salida / f"{nombre}.{ext}", dpi=CFG["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"Figura: {salida / nombre}.png/.pdf")


def semillas(texto: str) -> list[float]:
    return [float(x) for x in re.findall(r"s\d+:\s*([+\-−]?\d+\.\d+)", str(texto).replace("−", "-"))]


def cargar() -> dict[str, dict]:
    datos = {}
    for ds in CFG["datasets"]:
        st = cargar_yaml(ruta_config("stats.yaml", ds))["salidas"]
        ev = cargar_yaml(ruta_config("eval.yaml", ds))["tablas"]
        h = pd.read_csv(resolver_ruta(st["hipotesis"])).set_index("hipotesis")
        datos[ds] = {"h": h, "dist": resolver_ruta(st["distribuciones"]),
                     "deltas": pd.read_csv(resolver_ruta(ev["deltas"])),
                     "metricas": pd.read_csv(resolver_ruta(ev["metricas"]))}
    return datos


def leyenda_datasets(fig, y: float = 1.02) -> None:
    h = [Line2D([], [], color=COL[ds], marker=CFG["marcadores"][ds], ls="", ms=6, label=et)
         for ds, et in CFG["datasets"].items()]
    h.append(Line2D([], [], color=TINTA2, marker="o", mfc="white", ls="", ms=4, label="cada semilla"))
    fig.legend(handles=h, frameon=False, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, y))


# ---------------------------------------------------------------- 1. bosque

def fig_bosque(datos: dict) -> None:
    paneles = CFG["grupos_figura"]
    alto = [len(v) for v in paneles.values()]
    fig, ejes = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [1, 1]})
    titulos = {"map": "Diferencias de mAP@0.5", "ece": "Diferencias de ECE"}
    for eje, (clave, hips) in zip(ejes, paneles.items()):
        y0 = np.arange(len(hips))[::-1]
        for k, ds in enumerate(CFG["datasets"]):
            h = datos[ds]["h"]
            off = 0.16 if k == 0 else -0.16
            for y, hip in zip(y0, hips):
                r = h.loc[hip]
                eje.plot([r["IC_inf"], r["IC_sup"]], [y + off] * 2, color=COL[ds], lw=1.6, solid_capstyle="round")
                eje.plot(r["D_obs"], y + off, marker=CFG["marcadores"][ds], color=COL[ds], ms=6, ls="",
                         mec="white", mew=1.0, zorder=3)
                s = semillas(r["D_por_semilla"])
                eje.scatter(s, [y + off] * len(s), s=9, facecolors="white", edgecolors=COL[ds], linewidths=0.7,
                            zorder=2)
                if hip in CFG["confirmatorias"]:
                    sig = r["p_holm"] < CFG["alfa"]
                    eje.annotate(f"p={r['p_holm']:.3f}" + (" *" if sig else ""), xy=(1.0, y + off),
                                 xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                                 va="center", fontsize=6.5, color=TINTA if sig else TINTA2,
                                 fontweight="bold" if sig else "normal")
        eje.axvline(0, color=TINTA2, lw=0.8)
        if "H5" in hips:
            eje.axvline(-CFG["delta"], color=TINTA2, lw=0.8, ls="--")
            eje.text(-CFG["delta"], len(hips) - 0.45, "−δ (H5)", ha="center", fontsize=6.5, color=TINTA2)
        etiquetas = [f"{hip}{' (C)' if hip in CFG['confirmatorias'] else ' (E)'}" for hip in hips]
        eje.set_yticks(y0, etiquetas)
        eje.set_ylim(-0.6, len(hips) - 0.2)
        eje.set_title(titulos[clave], fontsize=9, color=TINTA)
        eje.set_xlabel("D  (← favorece al base · favorece al destilado →)")
        eje.grid(axis="x", color=REJILLA, lw=0.6)
        eje.set_axisbelow(True)
    leyenda_datasets(fig, 1.06)
    fig.text(0.01, -0.02, "Punto: D observado; barra: IC 95 % (H5: IC 90 %); C: confirmatoria (p de Holm, * < 0.05); "
             "E: exploratoria.", fontsize=6.5, color=TINTA2)
    fig.tight_layout()
    guardar(fig, "bosque_hipotesis")


# ---------------------------------------------------------------- 2. bootstrap

def fig_bootstrap(datos: dict) -> None:
    hips = CFG["confirmatorias"]
    dss = list(CFG["datasets"])
    fig, ejes = plt.subplots(len(hips), len(dss), figsize=(7.2, 1.45 * len(hips)), sharex="row")
    for i, hip in enumerate(hips):
        for j, ds in enumerate(dss):
            eje = ejes[i, j]
            dist = np.load(datos[ds]["dist"] / f"{hip}.npy")[1:]   # réplica 0 = muestra original
            r = datos[ds]["h"].loc[hip]
            eje.hist(dist, bins=40, color=COL[ds], alpha=0.35, edgecolor="none")
            eje.axvspan(r["IC_inf"], r["IC_sup"], color=COL[ds], alpha=0.10, lw=0)
            eje.axvline(r["D_obs"], color=COL[ds], lw=1.6)
            eje.axvline(0, color=TINTA2, lw=0.8)
            if hip == "H5":
                eje.axvline(-CFG["delta"], color=TINTA2, lw=0.8, ls="--")
            sig = r["p_holm"] < CFG["alfa"]
            eje.text(0.99, 0.92, f"D = {r['D_obs']:+.3f}\np Holm = {r['p_holm']:.3f}" + (" *" if sig else ""),
                     transform=eje.transAxes, ha="right", va="top", fontsize=6.5,
                     color=TINTA, fontweight="bold" if sig else "normal")
            eje.set_yticks([])
            eje.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            eje.spines["left"].set_visible(False)
            if i == 0:
                eje.set_title(CFG["datasets"][ds], fontsize=9, color=TINTA)
            if j == 0:
                eje.set_ylabel(hip, rotation=0, ha="right", va="center", fontsize=8.5, color=TINTA)
    fig.text(0.01, -0.01, "Histograma: 1 000 réplicas bootstrap de D; línea de color: D observado; franja: IC 95 % "
             "(H5: IC 90 %); línea gris: 0; discontinua: −δ.", fontsize=6.5, color=TINTA2)
    fig.tight_layout()
    guardar(fig, "bootstrap_confirmatorias")


# ---------------------------------------------------------------- 3. H2 = H1 + H3

def fig_descomposicion(datos: dict) -> None:
    casos = []
    for ds, et in CFG["datasets"].items():
        h = datos[ds]["h"]
        for h2, h3, met in (("H2a", "H3a", "PTQ"), ("H2b", "H3b", "QAT")):
            casos.append((f"{et}\n{met}", h.loc["H1", "D_obs"], h.loc[h3, "D_obs"], h.loc[h2, "D_obs"]))
    fig, eje = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(casos))
    ancho = 0.25
    nombres = {"H1": "H1: ventaja en FP32", "H3": "H3: menor pérdida", "H2": "H2: ventaja cuantizado"}
    for k, (clave, idx) in enumerate((("H1", 1), ("H3", 2), ("H2", 3))):
        v = [c[idx] for c in casos]
        xs = x + (k - 1) * ancho
        eje.bar(xs, v, width=ancho - 0.03, color=COL["componentes"][clave], label=nombres[clave])
        for xi, vi in zip(xs, v):
            eje.text(xi, vi + (0.0006 if vi >= 0 else -0.0006), f"{vi:+.3f}".replace("-", "−"), ha="center",
                     va="bottom" if vi >= 0 else "top", fontsize=6, color=TINTA)
    eje.axhline(0, color=TINTA2, lw=0.8)
    lim = max(abs(v) for c in casos for v in c[1:]) * 1.25
    eje.set_ylim(-lim, lim)
    eje.set_xticks(x, [c[0] for c in casos])
    eje.set_ylabel("D (mAP@0.5)")
    eje.grid(axis="y", color=REJILLA, lw=0.6)
    eje.set_axisbelow(True)
    eje.legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    guardar(fig, "descomposicion_h2")


# ---------------------------------------------------------------- 4 y 5. por semilla

def pendientes(eje, tabla: pd.DataFrame, columnas: list[str], etiquetas: list[str]) -> None:
    x = np.arange(len(columnas))
    for g in ("base", "kd"):
        sub = tabla[tabla["grupo"] == g]
        for _, r in sub.iterrows():
            eje.plot(x, r[columnas].values.astype(float), color=COL[g], lw=1.0, alpha=0.8, marker="o", ms=3.5)
            eje.text(x[-1] + 0.06, float(r[columnas[-1]]), f"s{int(r['semilla'])}", fontsize=5.5, color=COL[g],
                     va="center")
    eje.set_xticks(x, etiquetas)
    eje.set_xlim(-0.2, len(columnas) - 0.6)
    eje.grid(axis="y", color=REJILLA, lw=0.6)
    eje.set_axisbelow(True)


def leyenda_grupos(fig, y: float) -> None:
    h = [Line2D([], [], color=COL[g], marker="o", ms=4, label=et) for g, et in (("base", "Base"), ("kd", "Destilado"))]
    fig.legend(handles=h, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, y))


def fig_perdida(datos: dict) -> None:
    fig, ejes = plt.subplots(1, len(CFG["datasets"]), figsize=(7.0, 2.8), sharey=True)
    for eje, (ds, et) in zip(ejes, CFG["datasets"].items()):
        d = datos[ds]["deltas"]
        d = d[(d["motor"] == "tensorrt") & d["grupo"].isin(["base", "kd"]) & d["precision"].isin(CFG["metodos"])]
        t = d.pivot_table(index=["grupo", "semilla"], columns="precision", values="d_mAP50").reset_index()
        pendientes(eje, t, list(CFG["metodos"]), list(CFG["metodos"].values()))
        eje.axhline(0, color=TINTA2, lw=0.8)
        eje.set_title(et, fontsize=9, color=TINTA)
    ejes[0].set_ylabel("Pérdida de mAP@0.5 (FP32 − INT8)")
    leyenda_grupos(fig, 1.06)
    fig.tight_layout()
    guardar(fig, "perdida_por_semilla")


def fig_ece(datos: dict) -> None:
    fig, ejes = plt.subplots(1, len(CFG["datasets"]), figsize=(7.0, 2.8), sharey=True)
    precs = ["fp32"] + list(CFG["metodos"])
    for eje, (ds, et) in zip(ejes, CFG["datasets"].items()):
        m = datos[ds]["metricas"]
        m = m[(m["formato"] == "tensorrt") & m["grupo"].isin(["base", "kd"]) & m["precision"].isin(precs)]
        t = m.pivot_table(index=["grupo", "semilla"], columns="precision", values="ECE").reset_index()
        pendientes(eje, t, precs, ["FP32"] + list(CFG["metodos"].values()))
        eje.set_title(et, fontsize=9, color=TINTA)
    ejes[0].set_ylabel("ECE (menor = mejor calibrado)")
    leyenda_grupos(fig, 1.06)
    fig.tight_layout()
    guardar(fig, "ece_por_semilla")


def main() -> None:
    datos = cargar()
    fig_bosque(datos)
    fig_bootstrap(datos)
    fig_descomposicion(datos)
    fig_perdida(datos)
    fig_ece(datos)


if __name__ == "__main__":
    main()
