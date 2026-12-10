"""Diagrama de flujo PRISMA 2020 de la búsqueda de antecedentes (paper, Apéndice B).

Los conteos están en configs/prisma.yaml; el script comprueba que cuadren entre etapas antes de dibujar.
Uso: python -m src.report.prisma_flujo
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import yaml

RAIZ = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(RAIZ / "configs" / "prisma.yaml", encoding="utf-8"))

AZUL, AMARILLO, GRIS, BORDE = "#a9c4eb", "#fed966", "#f2f2f2", "#222222"


def validar(c):
    i, cr, rec, tc, inc = (c[k] for k in ("identificacion", "cribado_titulo_resumen", "recuperacion", "texto_completo", "incluidos"))
    eliminados = i["duplicados"] + i["automatizacion"] + i["otras_razones"]
    assert i["scopus"] + i["otros"] - eliminados == cr["cribados"], "identificación ≠ cribados"
    assert cr["cribados"] - sum(v[1] for v in cr["excluidos"].values()) == rec["buscados"], "cribado ≠ buscados"
    assert rec["buscados"] - rec["no_recuperados"] == tc["evaluados"], "recuperación ≠ evaluados"
    assert tc["evaluados"] - sum(v[1] for v in tc["excluidos"].values()) == inc["estudios"], "texto completo ≠ incluidos"


def caja(ax, x, y, w, h, texto, color="white", tam=10.5, negrita=False, centrado=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=color, ec=BORDE, lw=1.1))
    ax.text(x + (w / 2 if centrado else 0.012), y + h - 0.018, texto, ha="center" if centrado else "left", va="top",
            fontsize=tam, fontweight="bold" if negrita else "normal", linespacing=1.45, color="#111111")


def etiqueta_fase(ax, y, h, texto):
    ax.add_patch(FancyBboxPatch((0.012, y), 0.032, h, boxstyle="round,pad=0,rounding_size=0.012", fc=AZUL, ec="#7f9fd6", lw=1))
    ax.text(0.028, y + h / 2, texto, rotation=90, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#333333")


def flecha(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333333", mutation_scale=16))


def main():
    c = CFG
    validar(c)
    i, cr, rec, tc, inc = (c[k] for k in ("identificacion", "cribado_titulo_resumen", "recuperacion", "texto_completo", "incluidos"))
    fig = plt.figure(figsize=(13.5, 8.9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xi, wi, xd, wd = 0.062, 0.40, 0.525, 0.465

    ax.add_patch(FancyBboxPatch((0.062, 0.935), 0.928, 0.05, boxstyle="round,pad=0,rounding_size=0.01", fc=AMARILLO, ec="#c9a227", lw=1))
    ax.text(0.526, 0.96, "Identificación de estudios a través de bases de datos", ha="center", va="center", fontsize=12.5, fontweight="bold")

    etiqueta_fase(ax, 0.73, 0.18, "Identificación")
    etiqueta_fase(ax, 0.155, 0.56, "Cribado")
    etiqueta_fase(ax, 0.01, 0.13, "Incluidos")

    # Identificación
    caja(ax, xi, 0.76, wi, 0.15, f"Registros identificados de:\n   Scopus (n = {i['scopus']})\n   Otros repositorios (n = {i['otros']})")
    caja(ax, xd, 0.73, wd, 0.18, f"Registros eliminados antes del cribado:\n   Duplicados (n = {i['duplicados']})\n"
         f"   Marcados por automatización (n = {i['automatizacion']})\n   Eliminados por otras razones (n = {i['otras_razones']})*", GRIS)
    flecha(ax, xi + wi, 0.835, xd, 0.835)

    # Cribado por título y resumen
    n_exc = sum(v[1] for v in cr["excluidos"].values())
    lineas = "\n".join(f"   {k} {v[0]} (n = {v[1]})" for k, v in cr["excluidos"].items())
    caja(ax, xi, 0.55, wi, 0.075, f"Registros cribados por título y resumen\n   (n = {cr['cribados']})")
    caja(ax, xd, 0.46, wd, 0.25, f"Registros excluidos (n = {n_exc}):\n{lineas}", GRIS)
    flecha(ax, xi + wi, 0.5875, xd, 0.5875)
    flecha(ax, xi + wi / 2, 0.76, xi + wi / 2, 0.625)

    # Recuperación
    caja(ax, xi, 0.355, wi, 0.075, f"Informes buscados para recuperación\n   (n = {rec['buscados']})")
    caja(ax, xd, 0.355, wd, 0.075, f"Informes no recuperados (E7)\n   (n = {rec['no_recuperados']})", GRIS)
    flecha(ax, xi + wi, 0.3925, xd, 0.3925)
    flecha(ax, xi + wi / 2, 0.55, xi + wi / 2, 0.43)

    # Texto completo
    n_tc = sum(v[1] for v in tc["excluidos"].values())
    lineas = "\n".join(f"   {k} {v[0]} (n = {v[1]})" for k, v in tc["excluidos"].items())
    caja(ax, xi, 0.2, wi, 0.075, f"Informes evaluados para elegibilidad\n   (n = {tc['evaluados']})")
    caja(ax, xd, 0.17, wd, 0.115, f"Informes excluidos (n = {n_tc}):\n{lineas}", GRIS)
    flecha(ax, xi + wi, 0.2375, xd, 0.2375)
    flecha(ax, xi + wi / 2, 0.355, xi + wi / 2, 0.275)

    # Incluidos
    caja(ax, xi, 0.02, wi, 0.1, f"Estudios incluidos (n = {inc['estudios']})\nInformes de los estudios incluidos (n = {inc['informes']})")
    flecha(ax, xi + wi / 2, 0.2, xi + wi / 2, 0.12)

    salida = RAIZ / c["salida"]
    fig.savefig(salida, bbox_inches="tight", pad_inches=0.05)
    print("Guardado:", salida.relative_to(RAIZ))


if __name__ == "__main__":
    main()
