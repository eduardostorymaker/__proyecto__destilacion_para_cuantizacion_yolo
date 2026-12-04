"""Análisis por clase (descriptivo): distribución de clases, AP por clase, matriz de confusión y P/R/F1 por clase.

No evalúa ningún modelo: lee las predicciones de test ya guardadas en la Fase 6 / J6 (predictions.json, las mismas
de la mAP y el ECE), las etiquetas reales del split test, metrics.csv y dataset_stats.csv. Definiciones y punto de
operación en configs/analisis_clases.yaml.

Control: la diagonal de cada matriz (aciertos) debe igualar los aciertos del ECE guardados en metrics.csv
(n_det_ece × acierto_medio_ece), porque usa el mismo emparejamiento; si no, se detiene.

Uso (desde la raíz del proyecto, en WSL): python -m src.report.analisis_clases
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval.ece import cargar_gt, cargar_predicciones, iou_uno_contra_muchos  # noqa: E402
from src.utils.config import cargar_yaml, resolver_ruta  # noqa: E402
from src.utils.dataset import ruta_config  # noqa: E402

CFG = cargar_yaml("configs/analisis_clases.yaml")
TINTA, TINTA2, REJILLA = "#1f1f1e", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5b4ae", "axes.labelcolor": TINTA, "xtick.color": TINTA2,
                     "ytick.color": TINTA2})


# ---------------------------------------------------------------- cálculo

def matriz_confusion(gt: dict, preds: dict, nc: int, conf_min: float, iou_min: float) -> np.ndarray:
    """Filas = clase real (+ fondo en la última), columnas = clase predicha (+ fondo en la última)."""
    m = np.zeros((nc + 1, nc + 1), dtype=int)
    vacio = np.zeros((0, 6))
    for nombre, g in gt.items():
        p = preds.get(nombre, vacio)
        p = p[p[:, 1] >= conf_min]
        p = p[np.argsort(-p[:, 1], kind="stable")]
        libre = np.ones(len(g), dtype=bool)
        for det in p:
            j_real = None
            if libre.any():
                idx = np.flatnonzero(libre)
                ious = iou_uno_contra_muchos(det[2:6], g[idx, 1:5])
                j = int(np.argmax(ious))
                if ious[j] >= iou_min:
                    j_real = idx[j]
            if j_real is None:
                m[nc, int(det[0])] += 1                      # falsa alarma
            else:
                libre[j_real] = False
                m[int(g[j_real, 0]), int(det[0])] += 1       # acierto o confusión entre clases
        for k in np.flatnonzero(libre):
            m[int(g[k, 0]), nc] += 1                         # daño no detectado
    return m


def prf(m: np.ndarray, clases: list[str], sin: str) -> list[dict]:
    nc = len(clases)
    filas = []
    for c, nombre in enumerate(clases):
        tp = m[c, c]
        fp, fn = m[:, c].sum() - tp, m[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        filas.append({"clase": nombre, "TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": f1})
    for etq, sel in (("Macro", clases), (f"Macro sin {sin}", [c for c in clases if c != sin])):
        sub = [f for f in filas[:nc] if f["clase"] in sel]
        filas.append({"clase": etq, "TP": np.nan, "FP": np.nan, "FN": np.nan,
                      **{k: float(np.nanmean([f[k] for f in sub])) for k in ("P", "R", "F1")}})
    return filas


def resumen(df: pd.DataFrame, claves: list[str], metricas: list[str]) -> pd.DataFrame:
    g = df.groupby(claves, sort=False)[metricas]
    out = g.mean().add_suffix("_media").join(g.std(ddof=1).add_suffix("_de"))
    return out.reset_index()


# ---------------------------------------------------------------- figuras

def guardar(fig, nombre: str) -> None:
    salida = resolver_ruta(CFG["salidas"]["figuras"])
    salida.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida / f"{nombre}.png", dpi=CFG["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"Figura: {salida / nombre}.png")


def fig_distribucion(conteos: dict[str, pd.DataFrame]) -> None:
    fig, ejes = plt.subplots(1, len(conteos), figsize=(3.4 * len(conteos), 2.6))
    for eje, (etq, df) in zip(np.atleast_1d(ejes), conteos.items()):
        x = np.arange(len(df))
        eje.bar(x, df["instancias"], width=0.6, color=CFG["colores"]["barra"], edgecolor="white", linewidth=2)
        for xi, (n, pct, im) in enumerate(zip(df["instancias"], df["pct_instancias"], df["imagenes"])):
            eje.text(xi, n, f"{n:,}".replace(",", " ") + f"\n{pct:.0f} %", ha="center", va="bottom",
                     fontsize=7, color=TINTA)
        eje.set_xticks(x, [f"{c}\n({i:,} img)".replace(",", " ") for c, i in zip(df["clase"], df["imagenes"])])
        eje.set_title(etq, fontsize=9, color=TINTA)
        eje.set_ylabel("Instancias (train + val + test)")
        eje.set_ylim(0, df["instancias"].max() * 1.25)
        eje.grid(axis="y", color=REJILLA, lw=0.6)
        eje.set_axisbelow(True)
    fig.tight_layout()
    guardar(fig, "distribucion_clases")


def barras_grupos(eje, df: pd.DataFrame, clases: list[str], metrica: str, por_semilla: pd.DataFrame | None) -> None:
    """Barras base/KD por clase (media ± d.e.) con los puntos de cada semilla."""
    x = np.arange(len(clases))
    ancho = 0.36
    for k, g in enumerate(("base", "kd")):
        d = df[df["grupo"] == g].set_index("clase").reindex(clases)
        xs = x + (k - 0.5) * ancho
        eje.bar(xs, d[f"{metrica}_media"], width=ancho - 0.04, color=CFG["colores"][g], label=CFG["grupos"][g][0],
                yerr=d[f"{metrica}_de"], error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TINTA2})
        if por_semilla is not None:
            s = por_semilla[por_semilla["grupo"] == g]
            for xi, c in zip(xs, clases):
                v = s[s["clase"] == c][metrica]
                eje.scatter([xi] * len(v), v, s=7, facecolors="white", edgecolors=TINTA2, linewidths=0.6, zorder=3)
    eje.set_xticks(x, clases)
    eje.grid(axis="y", color=REJILLA, lw=0.6)
    eje.set_axisbelow(True)


def fig_ap(etq: str, nombre: str, ap: pd.DataFrame, ap_sem: pd.DataFrame, clases: list[str],
           maestro: pd.Series | None) -> None:
    metodos = CFG["metodos"]
    fig, ejes = plt.subplots(1, len(metodos), figsize=(2.6 * len(metodos), 2.5), sharey=True)
    for eje, (prec, tit) in zip(ejes, metodos.items()):
        barras_grupos(eje, ap[ap["metodo"] == prec], clases, "AP50", ap_sem[ap_sem["metodo"] == prec])
        if prec == "fp32" and maestro is not None:
            eje.scatter(np.arange(len(clases)), maestro.reindex(clases), marker="_", s=160, color=TINTA,
                        linewidths=1.6, zorder=4, label="Maestro")
        eje.set_title(tit, fontsize=9, color=TINTA)
    ejes[0].set_ylabel("AP@0.5")
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(etq, x=0.01, ha="left", fontsize=9, color=TINTA, y=1.08)
    fig.tight_layout()
    guardar(fig, f"ap_por_clase_{nombre}")


def fig_prf(etq: str, nombre: str, res: pd.DataFrame, sem: pd.DataFrame, cols: list[str]) -> None:
    metodos = CFG["metodos"]
    fig, ejes = plt.subplots(3, len(metodos), figsize=(2.9 * len(metodos), 6.2), sharey="row", sharex=True)
    for i, (met, tit_m) in enumerate((("P", "Precisión"), ("R", "Recall"), ("F1", "F1"))):
        for j, (prec, tit) in enumerate(metodos.items()):
            eje = ejes[i, j]
            barras_grupos(eje, res[res["metodo"] == prec], cols, met, sem[sem["metodo"] == prec])
            eje.set_ylim(0, 1)
            if i == 0:
                eje.set_title(tit, fontsize=9, color=TINTA)
            if j == 0:
                eje.set_ylabel(tit_m)
            eje.axvline(len(cols) - 1.5, color="#b5b4ae", lw=0.8, ls="--")
    h, l = ejes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(f"{etq} · confianza ≥ {CFG['conf_min']}, IoU ≥ {CFG['iou_min']}", x=0.01, ha="left",
                 fontsize=9, color=TINTA, y=1.03)
    fig.tight_layout()
    guardar(fig, f"prf_por_clase_{nombre}")


def fig_confusion(etq: str, nombre: str, matrices: dict, clases: list[str]) -> None:
    etiquetas = clases + ["Fondo"]
    grupos = [g for g in ("base", "kd")]
    metodos = CFG["metodos"]
    fig, ejes = plt.subplots(len(grupos), len(metodos), figsize=(3.1 * len(metodos), 3.0 * len(grupos)))
    for i, g in enumerate(grupos):
        for j, (prec, tit) in enumerate(metodos.items()):
            m = matrices[(g, prec)].astype(float)
            fila = m.sum(axis=1, keepdims=True)
            pct = np.divide(m, fila, out=np.zeros_like(m), where=fila > 0) * 100
            eje = ejes[i, j]
            eje.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            for r in range(m.shape[0]):
                for c in range(m.shape[1]):
                    if r == len(clases) and c == len(clases):
                        continue
                    eje.text(c, r, f"{int(m[r, c])}\n{pct[r, c]:.0f}%", ha="center", va="center", fontsize=5.6,
                             color="white" if pct[r, c] > 55 else TINTA)
            eje.set_xticks(range(len(etiquetas)), etiquetas, fontsize=6.5)
            eje.set_yticks(range(len(etiquetas)), etiquetas, fontsize=6.5)
            eje.tick_params(length=0)
            for s in eje.spines.values():
                s.set_visible(False)
            eje.set_title(f"{CFG['grupos'][g][0]} · {tit}", fontsize=8.5, color=TINTA)
            if j == 0:
                eje.set_ylabel("Clase real")
            if i == len(grupos) - 1:
                eje.set_xlabel("Clase predicha")
    fig.suptitle(f"{etq} · suma de 3 semillas · % por fila (fila Fondo: reparto de las falsas alarmas)",
                 x=0.01, ha="left", fontsize=9, color=TINTA)
    fig.tight_layout()
    guardar(fig, f"confusion_{nombre}")


# ---------------------------------------------------------------- principal

def procesar(dataset: str, etq: str) -> pd.DataFrame:
    ev = cargar_yaml(ruta_config("eval.yaml", dataset))
    dp = cargar_yaml(ruta_config("data_prep.yaml", dataset))
    clases = list(dp["clases"])
    nc, sin = len(clases), CFG["clase_sin"]
    salida = resolver_ruta(CFG["salidas"]["tablas"][dataset])
    salida.mkdir(parents=True, exist_ok=True)

    # 1. Distribución de clases
    st = pd.read_csv(resolver_ruta(dp["salidas"]["stats_csv"]))
    st = st[st["clase"].isin(clases)]
    conteo = st.groupby("clase", sort=False)[["imagenes", "instancias"]].sum().reindex(clases).reset_index()
    conteo["pct_instancias"] = 100 * conteo["instancias"] / conteo["instancias"].sum()
    conteo["instancias_test"] = st[st["split"] == "test"].set_index("clase").reindex(clases)["instancias"].values
    conteo["razon_mayoritaria"] = conteo["instancias"].max() / conteo["instancias"]
    conteo.to_csv(salida / "conteo_clases.csv", index=False)

    # 2. AP por clase (metrics.csv)
    met = pd.read_csv(resolver_ruta(ev["tablas"]["metricas"]))
    sel = met[(met["formato"] == CFG["motor"])]
    filas_ap = []
    for _, r in sel.iterrows():
        g = r["grupo"]
        if g not in CFG["grupos"] or r["precision"] not in CFG["grupos"][g][1]:
            continue
        ref = sel[(sel["modelo"] == r["modelo"]) & (sel["precision"] == "fp32")].iloc[0]
        for c in clases:
            filas_ap.append({"grupo": g, "semilla": r["semilla"], "metodo": r["precision"], "clase": c,
                             "AP50": r[f"AP50_{c}"], "AP50_95": r[f"AP50_95_{c}"],
                             "dAP50": ref[f"AP50_{c}"] - r[f"AP50_{c}"]})
    ap_sem = pd.DataFrame(filas_ap)
    ap = resumen(ap_sem, ["grupo", "metodo", "clase"], ["AP50", "AP50_95", "dAP50"])
    ap.to_csv(salida / "ap_por_clase.csv", index=False)

    # 3. Matriz de confusión y P/R/F1 por clase
    d = cargar_yaml(ev["data"])
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d[ev["split"]], raiz / d[ev["split"]].replace("images", "labels"))
    filas_prf, matrices = [], {}
    for _, r in sel.iterrows():
        g = r["grupo"]
        if g not in CFG["grupos"] or r["precision"] not in CFG["grupos"][g][1]:
            continue
        m = matriz_confusion(gt, cargar_predicciones(resolver_ruta(r["predicciones"])), nc,
                             CFG["conf_min"], CFG["iou_min"])
        aciertos_ece = round(r["n_det_ece"] * r["acierto_medio_ece"])
        if int(np.trace(m[:nc, :nc])) != aciertos_ece or int(m[:, :nc].sum()) != int(r["n_det_ece"]):
            raise RuntimeError(f"{r['modelo']} {r['precision']}: la matriz no reproduce el ECE "
                               f"({np.trace(m[:nc, :nc])} aciertos frente a {aciertos_ece})")
        matrices[(g, r["precision"])] = matrices.get((g, r["precision"]), 0) + m
        for f in prf(m, clases, sin):
            filas_prf.append({"modelo": r["modelo"], "grupo": g, "semilla": r["semilla"], "metodo": r["precision"],
                              **f})
    print(f"{etq}: matrices verificadas contra el ECE ({len(filas_prf) // (nc + 2)} modelos)")
    prf_sem = pd.DataFrame(filas_prf)
    prf_sem.to_csv(salida / "prf_por_modelo.csv", index=False)
    prf_res = resumen(prf_sem, ["grupo", "metodo", "clase"], ["P", "R", "F1"])
    prf_res.to_csv(salida / "prf_resumen.csv", index=False)
    for (g, prec), m in matrices.items():
        pd.DataFrame(m, index=[f"real_{c}" for c in clases] + ["real_fondo"],
                     columns=[f"pred_{c}" for c in clases] + ["pred_fondo"]).to_csv(
            salida / f"confusion_{g}_{prec}.csv")

    # Figuras del dataset
    maestro = ap_sem[(ap_sem["grupo"] == "maestro") & (ap_sem["metodo"] == "fp32")].set_index("clase")["AP50"]
    fig_ap(etq, dataset, ap, ap_sem, clases, maestro if len(maestro) else None)
    cols = clases + ["Macro"]
    fig_prf(etq, dataset, prf_res[prf_res["clase"].isin(cols)], prf_sem[prf_sem["clase"].isin(cols)], cols)
    fig_confusion(etq, dataset, matrices, clases)
    return conteo


def main() -> None:
    nombres = {"india": "India", "japan": "Japón"}
    conteos = {nombres[ds]: procesar(ds, nombres[ds]) for ds in CFG["datasets"]}
    fig_distribucion(conteos)


if __name__ == "__main__":
    main()
