"""Genera notebooks/umbral_confianza.ipynb: elección del umbral de confianza de operación de cada alumno, en
validación, con tres criterios (F1, F2 y recall de baches con precisión mínima), estabilidad por bootstrap y una
única evaluación en prueba. Configuración en configs/umbral_confianza.yaml.

Uso: python notebooks/generar_notebook_umbral.py
"""

from pathlib import Path

import nbformat as nbf

celdas = []


def md(texto: str) -> None:
    celdas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto: str) -> None:
    celdas.append(nbf.v4.new_code_cell(texto.strip("\n")))


md(r"""
# Umbral de confianza de operación de cada alumno YOLO11n

La evaluación del estudio usa la **mAP**, que no depende del umbral de confianza (recorre todos los umbrales). Pero
para **usar** un detector hay que fijar un umbral: las detecciones por debajo no se muestran. El estudio usó 0.25, el
valor por defecto de Ultralytics y el del ECE (D6), que no se eligió con los datos. Este notebook determina un umbral
para cada uno de los alumnos (6 por dataset, 12 en total).

**Reglas.**
1. El umbral se **elige en validación**; el conjunto de prueba se usa **una sola vez**, al final, para informar su
   desempeño frente a 0.25. Elegirlo en prueba sería ajustar a los datos con los que se evalúa.
2. El criterio se fija **antes** de mirar los números (`configs/umbral_confianza.yaml`). Se calculan tres:

| Criterio | Qué maximiza | Por qué |
|---|---|---|
| **F1** | F1 macro (promedio de las 4 clases) | Equilibrio entre falsas alarmas y daños no detectados |
| **F2** | F2 macro: el *recall* pesa 4 veces más que la precisión | En inspección vial un daño no detectado cuesta más que una falsa alarma |
| **recall D40** | *Recall* de baches con precisión de baches ≥ 0.50 | Encontrar baches sin inundar al inspector de falsas alarmas |

El recomendado (valor por defecto de la aplicación) es **F2**.

**Detección correcta:** IoU ≥ 0.5 con una caja real libre y misma clase, emparejando de mayor a menor confianza (el
mismo emparejamiento del ECE). Como el emparejamiento es voraz por confianza, subir el umbral solo quita las
detecciones de menor confianza y **no cambia** los emparejamientos de las demás: basta emparejar una vez (con
confianza 0.001) y acumular aciertos al recorrer los umbrales.

Es un análisis descriptivo posterior al estudio (registrado en `protocol_deviations.csv`); no cambia ninguna hipótesis.
""")

md("## 0. Parámetros")
code(r'''
CONFIG = "configs/umbral_confianza.yaml"
EVALUAR_VALIDACION = True     # False: reutiliza las predicciones de validación ya guardadas
ESCRIBIR_SALIDAS = True       # tabla, figura y umbrales para la aplicación
''')

code(r'''
import csv, json, time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CFG = yaml.safe_load(open(RAIZ / CONFIG, encoding="utf-8"))
UMBRALES = np.round(np.arange(CFG["umbrales"]["desde"], CFG["umbrales"]["hasta"] + 1e-9, CFG["umbrales"]["paso"]), 2)
SALIDA = RAIZ / CFG["salidas"]["ejecuciones"]


def conf_dir(ds):
    return RAIZ / "configs" if ds == "india" else RAIZ / "configs" / "japan"


def leer_yaml(ruta):
    return yaml.safe_load(open(RAIZ / ruta, encoding="utf-8"))


DATOS = {}
for ds in CFG["datasets"]:
    ev = yaml.safe_load(open(conf_dir(ds) / "eval.yaml", encoding="utf-8"))
    quant = yaml.safe_load(open(conf_dir(ds) / "quant.yaml", encoding="utf-8"))
    data = leer_yaml(ev["data"])
    DATOS[ds] = {"eval": ev, "data_yaml": RAIZ / ev["data"], "data": data, "pt": quant["modelos"],
                 "metricas": pd.read_csv(RAIZ / ev["tablas"]["metricas"])}
CLASES = [DATOS["india"]["data"]["names"][i] for i in sorted(DATOS["india"]["data"]["names"])]
I_BACHE = CLASES.index(CFG["clase_bache"])
print("Umbrales evaluados:", UMBRALES[0], "…", UMBRALES[-1], f"({len(UMBRALES)})", "| clases:", CLASES)
print("Criterio recomendado:", CFG["criterio_recomendado"], "| precisión mínima de baches:", CFG["p_min_D40"])
''')

md(r"""
## 1. Cajas reales, predicciones y emparejamiento

Mismas funciones que en `pruebas_modelos.ipynb`. `emparejar` devuelve, para cada detección, su imagen, su confianza,
su clase predicha y si es correcta; las cajas reales se cuentan por clase y por imagen (para el *bootstrap*).
""")
code(r'''
def cargar_gt(dir_imagenes: Path, dir_etiquetas: Path) -> dict:
    """{imagen: array (n, 5) con [clase, x1, y1, x2, y2] en píxeles}."""
    gt = {}
    for img in sorted(dir_imagenes.glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        filas = []
        etq = dir_etiquetas / f"{img.stem}.txt"
        if etq.exists():
            for linea in etq.read_text().splitlines():
                if linea.strip():
                    c, cx, cy, bw, bh = map(float, linea.split())
                    filas.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        gt[img.stem] = np.array(filas, dtype=float).reshape(-1, 5)
    return gt


def cargar_predicciones(ruta: Path) -> dict:
    preds = defaultdict(list)
    for d in json.loads(Path(ruta).read_text()):
        x, y, w, h = d["bbox"]
        preds[str(d["image_id"])].append([d["category_id"] - 1, d["score"], x, y, x + w, y + h])
    return {k: np.array(v, dtype=float) for k, v in preds.items()}


def iou_uno_contra_muchos(caja, cajas):
    x1 = np.maximum(caja[0], cajas[:, 0]); y1 = np.maximum(caja[1], cajas[:, 1])
    x2 = np.minimum(caja[2], cajas[:, 2]); y2 = np.minimum(caja[3], cajas[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(caja) + area(cajas) - inter, 1e-12)


def emparejar(gt: dict, preds: dict, nombres: list, iou_min: float) -> dict:
    """Empareja una vez (voraz por confianza) todas las detecciones; devuelve arrays por detección."""
    img, conf, cls, ok = [], [], [], []
    for i, n in enumerate(nombres):
        p = preds.get(n)
        if p is None or len(p) == 0:
            continue
        p = p[np.argsort(-p[:, 1], kind="stable")]
        g = gt[n]
        libre = np.ones(len(g), dtype=bool)
        for det in p:
            acierto = 0
            if libre.any():
                idx = np.flatnonzero(libre)
                ious = iou_uno_contra_muchos(det[2:6], g[idx, 1:5])
                j = int(np.argmax(ious))
                if ious[j] >= iou_min:
                    libre[idx[j]] = False
                    acierto = int(det[0] == g[idx[j], 0])
            img.append(i); conf.append(det[1]); cls.append(int(det[0])); ok.append(acierto)
    return {"img": np.array(img), "conf": np.array(conf), "cls": np.array(cls), "ok": np.array(ok)}


def cajas_reales(gt: dict, nombres: list, nc: int) -> np.ndarray:
    """Matriz (imágenes × clases) con el número de cajas reales."""
    m = np.zeros((len(nombres), nc), dtype=int)
    for i, n in enumerate(nombres):
        for c in gt[n][:, 0].astype(int):
            m[i, c] += 1
    return m
''')

md(r"""
## 2. Predicciones en validación

Cada alumno (best.pt FP32, el mismo modelo que el ONNX FP32 de la aplicación) se evalúa en el split de **validación**
con el protocolo D6 (letterbox 640 × 640, batch 1, confianza 0.001, IoU de NMS 0.7). Las predicciones se guardan en
`runs/notebook/umbral/`.
""")
code(r'''
from ultralytics import YOLO

E = CFG["evaluacion"]
pred_val = {}
t0 = time.perf_counter()
for ds in CFG["datasets"]:
    for m in CFG["modelos"]:
        destino = SALIDA / ds / m / "predictions.json"
        if EVALUAR_VALIDACION or not destino.exists():
            v = YOLO(str(RAIZ / DATOS[ds]["pt"][m]), task="detect").val(
                data=str(DATOS[ds]["data_yaml"]), split=E["split"], imgsz=E["imgsz"], batch=E["batch"], conf=E["conf"],
                iou=E["iou"], rect=E["rect"], save_json=True, plots=False, verbose=False, device=0,
                project=str(SALIDA / ds), name=m, exist_ok=True)
            print(f"  {ds:5s} {m:16s} val mAP@0.5 {v.box.map50:.4f}  ({time.perf_counter() - t0:.0f} s)")
        pred_val[(ds, m)] = destino
''')

code(r'''
VAL = {}
for ds in CFG["datasets"]:
    d = DATOS[ds]["data"]
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d["val"], raiz / d["val"].replace("images", "labels"))
    nombres = sorted(gt)
    VAL[ds] = {"nombres": nombres, "reales": cajas_reales(gt, nombres, len(CLASES)),
               "det": {m: emparejar(gt, cargar_predicciones(pred_val[(ds, m)]), nombres, CFG["iou_min"])
                       for m in CFG["modelos"]}}
    r = VAL[ds]["reales"].sum(axis=0)
    print(f"{ds}: {len(nombres)} imágenes de validación; cajas reales por clase {dict(zip(CLASES, r.tolist()))}")
''')

md(r"""
## 3. Precisión, *recall*, F1 y F2 para todos los umbrales

Para cada clase se ordenan sus detecciones por confianza y se acumulan aciertos: con umbral *t*, TP = aciertos con
confianza ≥ *t*, detecciones = todas las de confianza ≥ *t*, FN = cajas reales − TP.

$$P = \frac{TP}{\text{detecciones}},\quad R = \frac{TP}{\text{cajas reales}},\quad
F_\beta = \frac{(1+\beta^2)\,P\,R}{\beta^2 P + R}\qquad (\beta = 1:\ F1;\ \beta = 2:\ F2)$$

Las versiones **macro** promedian las clases con cajas reales. El argumento `pesos` repite imágenes (*bootstrap*).
""")
code(r'''
def curvas(det: dict, reales: np.ndarray, umbrales: np.ndarray, pesos: np.ndarray | None = None) -> dict:
    """P, R, F1 y F2 por clase (clases × umbrales) y sus promedios macro."""
    nc = reales.shape[1]
    w_img = np.ones(reales.shape[0]) if pesos is None else pesos
    n_real = (reales * w_img[:, None]).sum(axis=0)
    P = np.zeros((nc, len(umbrales))); R = np.zeros_like(P)
    for c in range(nc):
        sel = det["cls"] == c
        conf, ok, w = det["conf"][sel], det["ok"][sel], w_img[det["img"][sel]]
        orden = np.argsort(-conf)
        conf, ok, w = conf[orden], ok[orden], w[orden]
        tp_acum, det_acum = np.cumsum(ok * w), np.cumsum(w)
        k = np.searchsorted(-conf, -umbrales, side="right")          # nº de detecciones con confianza ≥ umbral
        tp = np.where(k > 0, tp_acum[np.maximum(k - 1, 0)], 0.0)
        nd = np.where(k > 0, det_acum[np.maximum(k - 1, 0)], 0.0)
        P[c] = np.divide(tp, nd, out=np.zeros_like(tp), where=nd > 0)
        R[c] = tp / n_real[c] if n_real[c] > 0 else np.nan
    fb = lambda b: np.divide((1 + b * b) * P * R, b * b * P + R, out=np.zeros_like(P), where=(b * b * P + R) > 0)
    hay = n_real > 0
    return {"P": P, "R": R, "F1": fb(1), "F2": fb(2),
            "P_macro": P[hay].mean(axis=0), "R_macro": np.nanmean(R[hay], axis=0),
            "F1_macro": fb(1)[hay].mean(axis=0), "F2_macro": fb(2)[hay].mean(axis=0)}


def elegir(cv: dict) -> dict:
    """Umbral de cada criterio (empates: el umbral más bajo, que conserva más recall)."""
    out = {"F1": UMBRALES[int(np.argmax(cv["F1_macro"]))], "F2": UMBRALES[int(np.argmax(cv["F2_macro"]))]}
    validos = np.flatnonzero(cv["P"][I_BACHE] >= CFG["p_min_D40"])
    out["recall_D40"] = UMBRALES[validos[np.argmax(cv["R"][I_BACHE][validos])]] if len(validos) else np.nan
    return out


CURVAS = {(ds, m): curvas(VAL[ds]["det"][m], VAL[ds]["reales"], UMBRALES) for ds in CFG["datasets"] for m in CFG["modelos"]}
ELEGIDOS = {k: elegir(cv) for k, cv in CURVAS.items()}
pd.DataFrame(ELEGIDOS).T.rename_axis(["dataset", "modelo"])
''')

md(r"""
## 4. ¿Qué tan estable es el umbral elegido?

* **Meseta:** rango de umbrales cuyo puntaje queda a ≤ 0.01 del máximo. Si es ancho, el "óptimo exacto" importa poco.
* ***Bootstrap*:** se remuestrean las imágenes de validación (B = 200, mismos índices para todos los modelos) y se
  vuelve a elegir el umbral en cada réplica; el IC 95 % muestra cuánto depende la elección de las imágenes concretas.
""")
code(r'''
def meseta(puntaje: np.ndarray, tol: float) -> tuple:
    ok = np.flatnonzero(puntaje >= puntaje.max() - tol)
    return UMBRALES[ok.min()], UMBRALES[ok.max()]


rng = np.random.default_rng(CFG["bootstrap"]["semilla"])
filas = []
for ds in CFG["datasets"]:
    n = len(VAL[ds]["nombres"])
    conteos = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(CFG["bootstrap"]["B"])]
    for m in CFG["modelos"]:
        cv, el = CURVAS[(ds, m)], ELEGIDOS[(ds, m)]
        boot = {c: [] for c in ("F1", "F2")}
        for w in conteos:
            e = elegir(curvas(VAL[ds]["det"][m], VAL[ds]["reales"], UMBRALES, w))
            boot["F1"].append(e["F1"]); boot["F2"].append(e["F2"])
        fila = {"dataset": ds, "modelo": m}
        for c in ("F1", "F2"):
            i = int(np.where(UMBRALES == el[c])[0][0])
            lo, hi = np.percentile(boot[c], [2.5, 97.5])
            m0, m1 = meseta(cv[f"{c}_macro"], CFG["tolerancia_meseta"])
            fila |= {f"umbral_{c}": el[c], f"{c}_val": cv[f"{c}_macro"][i], f"IC95_{c}": f"[{lo:.2f}, {hi:.2f}]",
                     f"meseta_{c}": f"[{m0:.2f}, {m1:.2f}]"}
        j = np.where(UMBRALES == el["recall_D40"])[0]
        fila |= {"umbral_recall_D40": el["recall_D40"],
                 "R_D40_val": cv["R"][I_BACHE][j[0]] if len(j) else np.nan,
                 "P_D40_val": cv["P"][I_BACHE][j[0]] if len(j) else np.nan}
        filas.append(fila)
ESTAB = pd.DataFrame(filas)
ESTAB.round(3)
''')

md(r"""
## 5. Curvas en validación

F1 y F2 macro y *recall* de baches según el umbral, para los 6 alumnos de cada dataset (azul: base; naranja:
destilado). Los puntos marcan el umbral elegido con F2; la línea gris, el 0.25 usado en el estudio.
""")
code(r'''
COL = {"base": "#3b8cf0", "kd": "#f07a3a"}
fig, ejes = plt.subplots(len(CFG["datasets"]), 3, figsize=(13, 3.4 * len(CFG["datasets"])), sharex=True)
for fila_ej, ds in zip(np.atleast_2d(ejes), CFG["datasets"]):
    for m in CFG["modelos"]:
        g = "kd" if "_kd_" in m else "base"
        cv = CURVAS[(ds, m)]
        estilo = dict(color=COL[g], lw=1.3, alpha=0.85, ls="-" if m.endswith("0") else ("--" if m.endswith("1") else ":"))
        for eje, clave in zip(fila_ej, ("F1_macro", "F2_macro")):
            eje.plot(UMBRALES, cv[clave], **estilo, label=m.replace("student_", ""))
        fila_ej[2].plot(UMBRALES, cv["R"][I_BACHE], **estilo)
        t = ELEGIDOS[(ds, m)]["F2"]
        i = int(np.where(UMBRALES == t)[0][0])
        fila_ej[1].plot(t, cv["F2_macro"][i], "o", color=COL[g], ms=5, mec="white")
    for eje, tit in zip(fila_ej, ("F1 macro", "F2 macro (recall × 4)", "Recall de baches (D40)")):
        eje.axvline(0.25, color="#9a9a9a", lw=0.9, ls="--")
        eje.set_title(f"{ds} · {tit}", fontsize=9)
        eje.grid(alpha=0.25)
    fila_ej[0].legend(fontsize=7, ncol=2, frameon=False)
for eje in np.atleast_2d(ejes)[-1]:
    eje.set_xlabel("Umbral de confianza")
plt.tight_layout()
if ESCRIBIR_SALIDAS:
    (RAIZ / CFG["salidas"]["figura"]).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(RAIZ / CFG["salidas"]["figura"], dpi=160, bbox_inches="tight")
plt.show()
''')

md(r"""
## 6. Evaluación en prueba (una sola vez)

Con el umbral elegido en validación (criterio recomendado) se calcula el desempeño en **prueba** y se compara con el
0.25 del estudio. Se usan las predicciones oficiales de prueba (Fase 6 / J6) del mismo modelo FP32.
""")
code(r'''
crit = CFG["criterio_recomendado"]
filas = []
for ds in CFG["datasets"]:
    d = DATOS[ds]["data"]
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d["test"], raiz / d["test"].replace("images", "labels"))
    nombres = sorted(gt)
    reales = cajas_reales(gt, nombres, len(CLASES))
    met = DATOS[ds]["metricas"].set_index(["modelo", "formato", "precision"])
    for m in CFG["modelos"]:
        det = emparejar(gt, cargar_predicciones(RAIZ / met.loc[(m, CFG["formato"], "fp32"), "predicciones"]),
                        nombres, CFG["iou_min"])
        elegido = ELEGIDOS[(ds, m)][crit]
        cv = curvas(det, reales, np.array([0.25, elegido]))
        for j, (nombre, t) in enumerate((("0.25 (estudio)", 0.25), (f"{crit} (validación)", elegido))):
            filas.append({"dataset": ds, "modelo": m, "umbral": nombre, "valor": t,
                          "P_macro": cv["P_macro"][j], "R_macro": cv["R_macro"][j], "F1_macro": cv["F1_macro"][j],
                          "F2_macro": cv["F2_macro"][j], "R_D40": cv["R"][I_BACHE][j], "P_D40": cv["P"][I_BACHE][j]})
PRUEBA = pd.DataFrame(filas)
resumen = PRUEBA.groupby(["dataset", "umbral"])[["valor", "P_macro", "R_macro", "F1_macro", "F2_macro", "R_D40", "P_D40"]].mean()
resumen.round(3)
''')
code(r'''
PRUEBA.pivot_table(index=["dataset", "modelo"], columns="umbral", values=["valor", "F2_macro", "R_D40", "P_D40"]).round(3)
''')

md(r"""
# Parte B. Combinación óptima de confianza e IoU de NMS

El NMS decide cuándo dos cajas son el mismo objeto: si se superponen con IoU ≥ el umbral de NMS, se queda la de mayor'''
confianza. Con 0.7 (estudio) sobreviven duplicados del mismo daño; con un valor muy bajo se suprimen daños reales
cercanos (baches contiguos, tramos de una grieta). Los dos parámetros interactúan, así que se buscan **juntos**:

* rejilla de IoU de NMS (0.30 a 0.85) × rejilla de confianza (0.05 a 0.90), con NMS por clase y entre clases;
* criterio **F2 macro** en validación; estabilidad con *bootstrap*; prueba una sola vez.

**Inferencia una sola vez.** Cada imagen pasa por el modelo una vez (letterbox 640 × 640, FP32) y se guardan los
candidatos anteriores al NMS (una clase por caja, la de mayor puntaje, como Ultralytics `predict` y la aplicación).
Luego el NMS se aplica para cada valor de la rejilla, sin volver a ejecutar el modelo.
""")
code(r'''
import cv2
import torch
import torchvision
from ultralytics.data.augment import LetterBox

NB = CFG["nms"]
IOUS = np.round(np.arange(NB["iou"]["desde"], NB["iou"]["hasta"] + 1e-9, NB["iou"]["paso"]), 2)
AGN = NB["agnostico"]
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
LB = LetterBox(new_shape=(640, 640), auto=False, stride=32)


def candidatos_crudos(pt: Path, rutas: list) -> list:
    """Salida del modelo antes del NMS, por imagen: cajas (entrada 640), confianza, clase y parámetros del letterbox."""
    modelo = YOLO(str(pt)).model.to(DISPOSITIVO).float().eval()
    out = []
    with torch.inference_mode():
        for ruta in rutas:
            img = cv2.imread(str(ruta))
            h, w = img.shape[:2]
            r = min(640 / h, 640 / w)
            izq, arr = round((640 - round(w * r)) / 2 - 0.1), round((640 - round(h * r)) / 2 - 0.1)
            x = LB(image=img)[..., ::-1].transpose(2, 0, 1)                     # BGR → RGB, CHW
            x = torch.from_numpy(np.ascontiguousarray(x)).to(DISPOSITIVO).float()[None] / 255
            y = modelo(x)
            y = (y[0] if isinstance(y, (list, tuple)) else y)[0].T             # (8400, 4 + nc)
            conf, cls = y[:, 4:].max(1)
            k = conf >= NB["conf_min_crudo"]
            cx, cy, bw, bh = y[k, :4].unbind(1)
            cajas = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            out.append({"cajas": cajas.cpu(), "conf": conf[k].cpu(), "cls": cls[k].cpu(), "r": r, "izq": izq, "arr": arr,
                        "w": w, "h": h})
    return out


def aplicar_nms(c: dict, iou: float, agnostico: bool) -> np.ndarray:
    """NMS (por clase o entre clases), máximo de detecciones y vuelta a coordenadas de la imagen original."""
    if len(c["conf"]) == 0:
        return np.zeros((0, 6))
    grupos = torch.zeros_like(c["cls"]) if agnostico else c["cls"]
    keep = torchvision.ops.batched_nms(c["cajas"], c["conf"], grupos, iou)[: NB["max_det"]]
    b = c["cajas"][keep].numpy().copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - c["izq"]) / c["r"], 0, c["w"])
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - c["arr"]) / c["r"], 0, c["h"])
    return np.column_stack([c["cls"][keep].numpy(), c["conf"][keep].numpy(), b])


CRUDOS_VAL = {}
t0 = time.perf_counter()
for ds in CFG["datasets"]:
    d = DATOS[ds]["data"]
    rutas = [Path(d["path"]) / d["val"] / f"{n}.jpg" for n in VAL[ds]["nombres"]]
    for m in CFG["modelos"]:
        CRUDOS_VAL[(ds, m)] = candidatos_crudos(RAIZ / DATOS[ds]["pt"][m], rutas)
    print(f"{ds}: candidatos de validación de 6 modelos ({time.perf_counter() - t0:.0f} s)")
''')

code(r'''
# Superficie de F2 macro: (NMS entre clases) × IoU de NMS × confianza, para cada modelo. Se guardan también las
# detecciones emparejadas de cada configuración para el bootstrap.
SUPERFICIE, EMPAREJADOS = {}, {}
t0 = time.perf_counter()
for ds in CFG["datasets"]:
    gt_val = {n: g for n, g in zip(VAL[ds]["nombres"], [None] * len(VAL[ds]["nombres"]))}
    d = DATOS[ds]["data"]
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d["val"], raiz / d["val"].replace("images", "labels"))
    nombres = VAL[ds]["nombres"]
    for m in CFG["modelos"]:
        sup = np.zeros((len(AGN), len(IOUS), len(UMBRALES)))
        for a, agn in enumerate(AGN):
            for i, iou in enumerate(IOUS):
                preds = {n: aplicar_nms(c, float(iou), agn) for n, c in zip(nombres, CRUDOS_VAL[(ds, m)])}
                det = emparejar(gt, preds, nombres, CFG["iou_min"])
                EMPAREJADOS[(ds, m, a, i)] = det
                sup[a, i] = curvas(det, VAL[ds]["reales"], UMBRALES)["F2_macro"]
        SUPERFICIE[(ds, m)] = sup
    print(f"{ds}: superficie de 6 modelos ({time.perf_counter() - t0:.0f} s)")

# Control: con NMS 0.7 por clase, la curva de F2 debe coincidir (casi) con la de la parte A, que usó las predicciones
# del validador de Ultralytics (que admite varias clases por caja, multi_label=True)
i07 = int(np.argmin(np.abs(IOUS - CFG["estudio"]["iou_nms"])))
dif = max(np.abs(SUPERFICIE[k][0, i07] - CURVAS[k]["F2_macro"]).max() for k in SUPERFICIE)
print(f"Control (NMS 0.7 por clase frente a la parte A): diferencia máxima de F2 macro = {dif:.4f}")
''')

md(r"""
## B.1 Mejor combinación por modelo y estabilidad

Se elige el par (IoU de NMS, confianza) y el tipo de NMS con mayor F2 macro en validación. La **meseta** cuenta los
pares a ≤ 0.01 del máximo; el ***bootstrap*** (B = 200) repite la elección remuestreando las imágenes de validación.
""")
code(r'''
def mejor_config(sup: np.ndarray) -> tuple:
    a, i, j = np.unravel_index(int(np.argmax(sup)), sup.shape)
    return a, i, j


rng = np.random.default_rng(CFG["bootstrap"]["semilla"])
filas, CONJUNTO = [], {}
for ds in CFG["datasets"]:
    n = len(VAL[ds]["nombres"])
    conteos = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(CFG["bootstrap"]["B"])]
    for m in CFG["modelos"]:
        sup = SUPERFICIE[(ds, m)]
        a, i, j = mejor_config(sup)
        CONJUNTO[(ds, m)] = {"agnostico": bool(AGN[a]), "iou_nms": float(IOUS[i]), "conf": float(UMBRALES[j])}
        mes = np.argwhere(sup >= sup.max() - CFG["tolerancia_meseta"])
        boot_iou, boot_conf = [], []
        for w in conteos:
            sb = np.array([[curvas(EMPAREJADOS[(ds, m, aa, ii)], VAL[ds]["reales"], UMBRALES, w)["F2_macro"]
                            for ii in range(len(IOUS))] for aa in range(len(AGN))])
            ab, ib, jb = mejor_config(sb)
            boot_iou.append(IOUS[ib]); boot_conf.append(UMBRALES[jb])
        estudio_i = int(np.argmin(np.abs(IOUS - CFG["estudio"]["iou_nms"])))
        solo_conf = ELEGIDOS[(ds, m)]["F2"]
        filas.append({
            "dataset": ds, "modelo": m,
            "nms_entre_clases": AGN[a], "iou_nms": IOUS[i], "conf": UMBRALES[j], "F2_val": sup[a, i, j],
            "IC95_iou_nms": f"[{np.percentile(boot_iou, 2.5):.2f}, {np.percentile(boot_iou, 97.5):.2f}]",
            "IC95_conf": f"[{np.percentile(boot_conf, 2.5):.2f}, {np.percentile(boot_conf, 97.5):.2f}]",
            "meseta_iou_nms": f"[{IOUS[mes[:, 1].min()]:.2f}, {IOUS[mes[:, 1].max()]:.2f}]",
            "F2_val_solo_conf": sup[0, estudio_i, int(np.where(UMBRALES == solo_conf)[0][0])],
            "F2_val_estudio": sup[0, estudio_i, int(np.where(UMBRALES == CFG["estudio"]["conf"])[0][0])],
        })
CONJ = pd.DataFrame(filas)
CONJ.round(3)
''')

md(r"""
## B.2 Superficie de F2 (NMS por clase)

Cada panel es un modelo: eje horizontal, confianza; eje vertical, IoU de NMS; color, F2 macro en validación. La cruz
marca el mejor par; el círculo, el del estudio (confianza 0.25, NMS 0.7).
""")
code(r'''
fig, ejes = plt.subplots(len(CFG["datasets"]), len(CFG["modelos"]), figsize=(3.1 * len(CFG["modelos"]), 2.9 * len(CFG["datasets"])),
                         sharex=True, sharey=True)
for fila_ej, ds in zip(np.atleast_2d(ejes), CFG["datasets"]):
    vmax = max(SUPERFICIE[(ds, m)][0].max() for m in CFG["modelos"])     # misma escala para los 6 modelos del dataset
    for eje, m in zip(fila_ej, CFG["modelos"]):
        sup = SUPERFICIE[(ds, m)][0]
        im = eje.imshow(sup, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                        extent=[UMBRALES[0], UMBRALES[-1], IOUS[0] - 0.025, IOUS[-1] + 0.025])
        c = CONJUNTO[(ds, m)]
        eje.plot(c["conf"], c["iou_nms"], "x", color="white", ms=8, mew=2)
        eje.plot(CFG["estudio"]["conf"], CFG["estudio"]["iou_nms"], "o", mfc="none", mec="white", ms=7)
        eje.set_title(f"{ds} · {m.replace('student_', '')}" + (" (entre clases)" if c["agnostico"] else ""), fontsize=8)
        eje.set_xlim(0.05, 0.6)
    fila_ej[0].set_ylabel("IoU de NMS")
    fig.colorbar(im, ax=fila_ej, shrink=0.9, label=f"F2 macro ({ds}, validación)")
for eje in np.atleast_2d(ejes)[-1]:
    eje.set_xlabel("Confianza")
if ESCRIBIR_SALIDAS:
    plt.savefig(RAIZ / CFG["salidas"]["figura_conjunta"], dpi=150, bbox_inches="tight")
plt.show()
''')

md(r"""
## B.3 Prueba (una sola vez): estudio, solo confianza y combinación

Tres configuraciones por modelo, con la misma inferencia en prueba: la del estudio (confianza 0.25, NMS 0.7), la de
la parte A (confianza F2, NMS 0.7) y la combinación de la parte B.
""")
code(r'''
filas = []
for ds in CFG["datasets"]:
    d = DATOS[ds]["data"]
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d["test"], raiz / d["test"].replace("images", "labels"))
    nombres = sorted(gt)
    reales = cajas_reales(gt, nombres, len(CLASES))
    rutas = [raiz / d["test"] / f"{n}.jpg" for n in nombres]
    for m in CFG["modelos"]:
        crudos = candidatos_crudos(RAIZ / DATOS[ds]["pt"][m], rutas)
        c = CONJUNTO[(ds, m)]
        configs = {"estudio (0.25 · NMS 0.7)": (CFG["estudio"]["conf"], CFG["estudio"]["iou_nms"], False),
                   "solo confianza (F2 · NMS 0.7)": (ELEGIDOS[(ds, m)]["F2"], CFG["estudio"]["iou_nms"], False),
                   "confianza + NMS (F2)": (c["conf"], c["iou_nms"], c["agnostico"])}
        for nombre, (conf, iou, agn) in configs.items():
            preds = {n: aplicar_nms(cc, iou, agn) for n, cc in zip(nombres, crudos)}
            cv = curvas(emparejar(gt, preds, nombres, CFG["iou_min"]), reales, np.array([conf]))
            filas.append({"dataset": ds, "modelo": m, "config": nombre, "conf": conf, "iou_nms": iou, "entre_clases": agn,
                          "P_macro": cv["P_macro"][0], "R_macro": cv["R_macro"][0], "F1_macro": cv["F1_macro"][0],
                          "F2_macro": cv["F2_macro"][0], "R_D40": cv["R"][I_BACHE][0], "P_D40": cv["P"][I_BACHE][0]})
PRUEBA_B = pd.DataFrame(filas)
PRUEBA_B.groupby(["dataset", "config"], sort=False)[["conf", "iou_nms", "P_macro", "R_macro", "F1_macro", "F2_macro", "R_D40", "P_D40"]].mean().round(3)
''')

md(r"""
## 7. Guardar'''

* `results/tables/umbral_confianza.csv`: umbrales de los tres criterios, estabilidad y desempeño en validación.
* `results/tables/umbral_confianza_nms.csv` (+ `_prueba.csv`): combinación confianza × NMS por modelo.
* `../aplicacion_destilacion_yolo/data/umbrales.json` (repositorio de la aplicación): par recomendado de cada modelo (confianza, IoU de NMS y tipo de
  NMS), valores por defecto de la aplicación; incluye el umbral de la parte A.
""")
code(r'''
if ESCRIBIR_SALIDAS:
    tabla = ESTAB.merge(PRUEBA[PRUEBA["umbral"] != "0.25 (estudio)"][["dataset", "modelo", "F2_macro", "R_D40", "P_D40"]]
                        .rename(columns={"F2_macro": "F2_prueba", "R_D40": "R_D40_prueba", "P_D40": "P_D40_prueba"}),
                        on=["dataset", "modelo"])
    tabla["criterio_recomendado"] = crit
    (RAIZ / CFG["salidas"]["tabla"]).parent.mkdir(parents=True, exist_ok=True)
    tabla.round(4).to_csv(RAIZ / CFG["salidas"]["tabla"], index=False)
    CONJ.round(4).to_csv(RAIZ / CFG["salidas"]["tabla_conjunta"], index=False)
    PRUEBA_B.round(4).to_csv(str(RAIZ / CFG["salidas"]["tabla_conjunta"]).replace(".csv", "_prueba.csv"), index=False)
    app = {f"{ds}-{m}": {"umbral": CONJUNTO[(ds, m)]["conf"], "iou_nms": CONJUNTO[(ds, m)]["iou_nms"],
                         "agnostico": CONJUNTO[(ds, m)]["agnostico"], "criterio": f"{crit} (confianza + NMS)",
                         "umbral_solo_confianza": float(ELEGIDOS[(ds, m)][crit]),
                         "umbrales": {k: (None if np.isnan(v) else float(v)) for k, v in ELEGIDOS[(ds, m)].items()}}
           for ds in CFG["datasets"] for m in CFG["modelos"]}
    (RAIZ / CFG["salidas"]["app"]).write_text(json.dumps(app, indent=1), encoding="utf-8")
    print("Guardado:", CFG["salidas"]["tabla"], CFG["salidas"]["tabla_conjunta"], CFG["salidas"]["app"])
''')

nb = nbf.v4.new_notebook()
nb["cells"] = celdas
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (yolokd)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
destino = Path(__file__).with_name("umbral_confianza.ipynb")
nbf.write(nb, destino)
print(f"{destino} ({len(celdas)} celdas)")
