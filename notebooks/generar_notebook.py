"""Genera notebooks/pruebas_modelos.ipynb (notebook legible con las pruebas de los modelos, sin entrenamientos ni
latencia). El código de cada celda es autocontenido: no importa nada de src/, para que se lea de arriba abajo.

Uso: python notebooks/generar_notebook.py
"""

from pathlib import Path

import nbformat as nbf

celdas = []


def md(texto: str) -> None:
    celdas.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto: str) -> None:
    celdas.append(nbf.v4.new_code_cell(texto.strip("\n")))


# =====================================================================================================================
md(r"""
# Pruebas de los modelos: destilación de conocimiento frente a pérdida por cuantización en YOLO11n

Este notebook reúne, en un solo lugar y con el código visible, **todas las pruebas que se pueden ejecutar sobre los
modelos ya entrenados** del proyecto (detección de daños viales en RDD2022, subconjuntos India y Japón).

| Incluye | No incluye |
|---|---|
| Datos de prueba y su distribución por clase | Entrenamiento del maestro y de los alumnos (horas de GPU) |
| Inventario de los 52 modelos y verificación de su huella SHA-256 | Exportación y cuantización (los motores ya están construidos) |
| Evaluación en test (mAP, AP por clase, precisión, *recall*) | Medición de latencia (exige el reloj de la GPU fijado y el sistema sin carga) |
| Pérdida por cuantización dentro del mismo motor y control de consistencia | |
| Calibración (ECE) y diagrama de fiabilidad | |
| Análisis por clase: matriz de confusión, P, R y F1 | |
| *Bootstrap* pareado, las 10 hipótesis (P1–P5) y corrección de Holm | |

**Modelos por dataset.** 1 maestro YOLO11m y 6 alumnos YOLO11n (3 *base* y 3 destilados con CWD, semillas 0, 1 y 2),
exportados a TensorRT (GPU: FP32, FP16, INT8 PTQ, INT8 PTQ-MO y INT8 QAT) y OpenVINO (CPU: FP32 e INT8).

**Cómo ejecutarlo.** En WSL, con el entorno del proyecto (`~/.venvs/yolokd`, que tiene Ultralytics 8.4.164, TensorRT 10
y OpenVINO) como *kernel*, y desde la carpeta `notebooks/`. Los datos de prueba deben estar en `~/datasets/` (como en el
resto del proyecto). Tiempo aproximado por dataset: evaluación de la muestra 5 min (de los 52 modelos, 25 min); ECE
1 min; análisis por clase 1 min; *bootstrap* con B = 1 000, unos 15 min.

**Cómo se comprueba.** Cada sección compara lo que calcula con los resultados oficiales del repositorio
(`results/metrics.csv`, `results/tables/hypothesis_tests.csv`, ...) e imprime la diferencia máxima.
""")

md(r"""
## 0. Parámetros
""")
code(r'''
DATASET = "india"        # "india" o "japan"
EVALUAR = "muestra"      # "muestra": los modelos de MUESTRA en todos sus formatos; "todos": los 52; "ninguno"
MUESTRA = ["student_base_s0", "student_kd_s0"]
B = 1000                 # remuestreos del bootstrap (1 000 = los del estudio; menos = más rápido, no idéntico)
''')

code(r'''
import csv, hashlib, json, re, time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CONF = RAIZ / "configs" if DATASET == "india" else RAIZ / "configs" / "japan"
RES = RAIZ / "results" if DATASET == "india" else RAIZ / "results" / "japan"
SALIDA = RAIZ / "runs" / "notebook" / DATASET          # evaluaciones del notebook (no toca los resultados oficiales)


def leer_yaml(ruta):
    return yaml.safe_load(open(RAIZ / ruta if not Path(ruta).is_absolute() else ruta, encoding="utf-8"))


EVAL = leer_yaml(CONF / "eval.yaml")       # protocolo de evaluación (D6)
STATS = leer_yaml(CONF / "stats.yaml")     # plan estadístico (D7)
DATA = leer_yaml(EVAL["data"])             # rutas del dataset YOLO
CLASES = [DATA["names"][i] for i in sorted(DATA["names"])]
print("Dataset:", DATASET, "| clases:", CLASES, "| datos:", DATA["path"])
print("Protocolo D6:", {k: EVAL[k] for k in ("split", "imgsz", "batch", "conf", "iou", "rect")})
print("ECE:", EVAL["ece"])
''')

# =====================================================================================================================
md(r"""
## 1. Datos de prueba

La partición 70/15/15 se hizo con estratificación iterativa multietiqueta (semilla 42) sobre el `train` oficial de
RDD2022. Aquí se cuentan, directamente de los archivos de etiquetas YOLO, las imágenes y las instancias de cada clase
en cada partición, y se comparan con la tabla oficial (`dataset_stats.csv`).
""")
code(r'''
raiz_datos = Path(DATA["path"])
filas = []
for split in ("train", "val", "test"):
    dir_img = raiz_datos / DATA[split]
    dir_etq = Path(str(dir_img).replace("images", "labels"))
    imagenes = sorted(dir_img.glob("*.jpg"))
    inst, con_clase, fondo = defaultdict(int), defaultdict(int), 0
    for img in imagenes:
        etq = dir_etq / f"{img.stem}.txt"
        cls = [int(l.split()[0]) for l in etq.read_text().splitlines() if l.strip()] if etq.exists() else []
        fondo += not cls
        for c in cls:
            inst[c] += 1
        for c in set(cls):
            con_clase[c] += 1
    for c, nombre in enumerate(CLASES):
        filas.append({"split": split, "clase": nombre, "imagenes": con_clase[c], "instancias": inst[c]})
    filas.append({"split": split, "clase": "fondo (sin daños)", "imagenes": fondo, "instancias": 0})
conteo = pd.DataFrame(filas)

oficial = pd.read_csv(RES / "tables" / "dataset_stats.csv")
comp = conteo.merge(oficial, on=["split", "clase"], suffixes=("", "_oficial"))
print("Coincide con dataset_stats.csv:",
      bool((comp["imagenes"] == comp["imagenes_oficial"]).all() and (comp["instancias"] == comp["instancias_oficial"]).all()))
conteo.pivot(index="clase", columns="split", values="instancias")
''')
code(r'''
tot = conteo[conteo["clase"].isin(CLASES)].groupby("clase", sort=False)["instancias"].sum()
fig, eje = plt.subplots(figsize=(5, 2.6))
eje.bar(tot.index, tot.values, color="#2a78d6")
for x, v in enumerate(tot.values):
    eje.text(x, v, f"{v}\n{100 * v / tot.sum():.0f} %", ha="center", va="bottom", fontsize=8)
eje.set_ylabel("Instancias (train + val + test)")
eje.set_ylim(0, tot.max() * 1.3)
eje.set_title(f"Distribución de clases ({DATASET})")
eje.spines[["top", "right"]].set_visible(False)
plt.show()
''')

# =====================================================================================================================
md(r"""
## 2. Inventario de modelos y verificación de su huella

Los 7 modelos FP32 (`best.pt`) son el punto de partida de toda la cuantización; cada versión cuantizada se generó por
separado a partir de ellos. Cada motor exportado se construyó **una sola vez** y se registró con su huella SHA-256 en
`results/tables/engines.csv`. Antes de evaluar un motor se recalcula su huella: si alguien lo hubiera reconstruido o
modificado, la evaluación se detiene.
""")
code(r'''
quant = leer_yaml(CONF / "quant.yaml")
modelos = [{"modelo": m, "formato": "pytorch", "precision": "fp32", "ruta": pt} for m, pt in quant["modelos"].items()]
modelos += list(csv.DictReader(open(RES / "tables" / "exports.csv", encoding="utf-8")))
inventario = pd.DataFrame(modelos)[["modelo", "formato", "precision", "ruta"]]
print(len(inventario), "modelos")
inventario.pivot_table(index=["formato", "precision"], values="modelo", aggfunc="count").rename(columns={"modelo": "n"})
''')
code(r'''
def sha256_ruta(ruta: Path) -> str:
    """Huella de un archivo (.engine) o de una carpeta (modelo OpenVINO: nombre relativo + contenido de cada archivo)."""
    h = hashlib.sha256()
    archivos = sorted(f for f in ruta.rglob("*") if f.is_file()) if ruta.is_dir() else [ruta]
    for f in archivos:
        if ruta.is_dir():
            h.update(str(f.relative_to(ruta)).encode())
        with open(f, "rb") as fh:
            for bloque in iter(lambda: fh.read(1 << 20), b""):
                h.update(bloque)
    return h.hexdigest()


registro = {r["ruta"]: r for r in csv.DictReader(open(RAIZ / "results" / "tables" / "engines.csv", encoding="utf-8"))}

if EVALUAR == "todos":
    a_evaluar = inventario
elif EVALUAR == "muestra":
    a_evaluar = inventario[inventario["modelo"].isin(MUESTRA)]
else:
    a_evaluar = inventario.iloc[0:0]

for _, r in a_evaluar.iterrows():
    if r["formato"] == "pytorch":
        continue                                   # los .pt no son motores exportados: no están en el registro
    ok = sha256_ruta(RAIZ / r["ruta"]) == registro[r["ruta"]]["sha256"]
    assert ok, f"La huella de {r['ruta']} no coincide con engines.csv"
print(f"Huellas verificadas: {int((a_evaluar['formato'] != 'pytorch').sum())} motores a evaluar, todos sin cambios")
''')

# =====================================================================================================================
md(r"""
## 3. Evaluación en el conjunto de prueba (D6)

Mismo protocolo para todos los modelos, incluido el `.pt` FP32: imágenes rellenadas a un cuadrado de 640 × 640
(`rect=False`, como los motores de forma fija), batch 1, umbral de confianza 0.001 e IoU 0.7 en la supresión de no
máximos. TensorRT y PyTorch se ejecutan en la GPU y OpenVINO en la CPU.

Además de las métricas de Ultralytics, se guardan sus **aciertos exactos por imagen** (`tp` a 10 umbrales de IoU), que
luego usa el *bootstrap* para reproducir la mAP sin el redondeo de `predictions.json`.
""")
code(r'''
from ultralytics import YOLO
from ultralytics.utils import metrics as ul_metrics

# Captura de los aciertos por imagen que calcula Ultralytics durante la validación
_CAPTURA = []
if not hasattr(ul_metrics.DetMetrics, "_update_stats_original"):
    ul_metrics.DetMetrics._update_stats_original = ul_metrics.DetMetrics.update_stats


def _update_stats_con_captura(self, stat):
    _CAPTURA.append({k: np.asarray(stat[k]) for k in ("tp", "conf", "pred_cls")} | {"im_name": stat["im_name"]})
    return ul_metrics.DetMetrics._update_stats_original(self, stat)


ul_metrics.DetMetrics.update_stats = _update_stats_con_captura


def evaluar(modelo: str, formato: str, precision: str, ruta: str) -> dict:
    """Evalúa un modelo en test con el protocolo D6 y guarda predicciones y aciertos por imagen."""
    _CAPTURA.clear()
    nombre = f"{modelo}_{formato}_{precision}"
    v = YOLO(str(RAIZ / ruta), task="detect").val(
        data=str(RAIZ / EVAL["data"]), split=EVAL["split"], imgsz=EVAL["imgsz"], batch=EVAL["batch"],
        conf=EVAL["conf"], iou=EVAL["iou"], rect=EVAL["rect"], save_json=True, plots=False, verbose=False,
        device="cpu" if formato == "openvino" else 0, project=str(SALIDA), name=nombre, exist_ok=True)
    np.savez_compressed(Path(v.save_dir) / "stats_por_imagen.npz",
                        nombres=np.array([Path(c["im_name"]).stem for c in _CAPTURA]),
                        img=np.concatenate([np.full(len(c["conf"]), i) for i, c in enumerate(_CAPTURA)]),
                        tp=np.concatenate([c["tp"].reshape(-1, 10) for c in _CAPTURA]).astype(bool),
                        conf=np.concatenate([c["conf"] for c in _CAPTURA]),
                        pred_cls=np.concatenate([c["pred_cls"] for c in _CAPTURA]))
    ap50 = {v.names[i]: float(a) for i, a in zip(v.box.ap_class_index, v.box.ap50)}
    return {"modelo": modelo, "formato": formato, "precision": precision,
            "mAP50": float(v.box.map50), "mAP50_95": float(v.box.map), **{f"AP50_{c}": ap50.get(c) for c in CLASES},
            "P": float(v.box.mp), "R": float(v.box.mr), "predicciones": str(Path(v.save_dir) / "predictions.json")}
''')
code(r'''
oficiales = pd.read_csv(RES / "metrics.csv")
evaluados = []
t0 = time.perf_counter()
for _, r in a_evaluar.iterrows():
    evaluados.append(evaluar(r["modelo"], r["formato"], r["precision"], r["ruta"]))
    print(f"  {r['modelo']:16s} {r['formato']:9s} {r['precision']:10s} mAP50 {evaluados[-1]['mAP50']:.4f}"
          f"  ({time.perf_counter() - t0:.0f} s)")

if evaluados:
    ev = pd.DataFrame(evaluados).merge(oficiales, on=["modelo", "formato", "precision"], suffixes=("", "_oficial"))
    for m in ("mAP50", "mAP50_95"):
        ev[f"dif_{m}"] = ev[m] - ev[f"{m}_oficial"]
    print("\nDiferencia máxima con metrics.csv:  mAP@0.5 = %.6f   mAP@0.5:0.95 = %.6f"
          % (ev["dif_mAP50"].abs().max(), ev["dif_mAP50_95"].abs().max()))
    ev[["modelo", "formato", "precision", "mAP50", "mAP50_oficial", "dif_mAP50", "mAP50_95", "dif_mAP50_95"]].round(5)
''')

md(r"""
### 3.1 Control de consistencia y pérdida por cuantización

* **Consistencia:** el `.pt` FP32 debe dar la misma mAP@0.5 que su motor TensorRT FP32 (|Δ| < 0.002); si no, el
  preprocesado o la exportación tendrían un problema y las pérdidas no serían comparables.
* **Pérdida por cuantización:** se calcula **dentro del mismo motor**: GPU = TensorRT FP32 − TensorRT cuantizado;
  CPU = OpenVINO FP32 − OpenVINO INT8. Se usa la tabla oficial de los 52 modelos.
""")
code(r'''
m = oficiales.set_index(["modelo", "formato", "precision"])
cons = pd.DataFrame([{"modelo": mod, "mAP50_pt": m.loc[(mod, "pytorch", "fp32"), "mAP50"],
                      "mAP50_trt_fp32": m.loc[(mod, "tensorrt", "fp32"), "mAP50"]}
                     for mod in quant["modelos"]])
cons["dif"] = cons["mAP50_pt"] - cons["mAP50_trt_fp32"]
cons["ok"] = cons["dif"].abs() < EVAL["consistencia_max_dmap50"]
print("Consistencia en los 7 modelos:", bool(cons["ok"].all()), "| diferencia máxima:", round(cons["dif"].abs().max(), 5))
cons.round(5)
''')
code(r'''
filas = []
for (mod, fmt, prec), r in m.iterrows():
    if prec == "fp32":
        continue
    ref = m.loc[(mod, fmt, "fp32")]
    filas.append({"grupo": r["grupo"], "motor": fmt, "metodo": prec,
                  "dmAP50": ref["mAP50"] - r["mAP50"], "ECE": r["ECE"]})
perdida = pd.DataFrame(filas)
orden = {"fp16": 0, "int8": 1, "mopt_int8": 2, "qat_int8": 3}
resumen = (perdida.groupby(["motor", "metodo", "grupo"]).agg(dmAP50=("dmAP50", "mean"), de=("dmAP50", "std"),
                                                             ECE=("ECE", "mean")).round(3))
resumen
''')

# =====================================================================================================================
md(r"""
## 4. Calibración (ECE)

El error de calibración esperado mide si la confianza del detector coincide con su tasa de aciertos:

$$\mathrm{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{n}\,\bigl|\mathrm{acierto}(B_m) - \mathrm{confianza}(B_m)\bigr|$$

Definición usada (D6): detecciones con confianza ≥ 0.25; en cada imagen se recorren de mayor a menor confianza y cada
una se empareja con la caja real **todavía libre** de mayor IoU (de cualquier clase); si ese IoU ≥ 0.5, la detección
es correcta cuando coincide la clase. 15 intervalos de igual ancho en [0, 1].

Se recalcula para los 52 modelos a partir de sus predicciones de la evaluación oficial y se compara con `metrics.csv`.
""")
code(r'''
from PIL import Image


def cargar_gt(dir_imagenes: Path, dir_etiquetas: Path) -> dict:
    """{imagen: array (n, 5) con [clase, x1, y1, x2, y2] en píxeles}."""
    gt = {}
    for img in sorted(dir_imagenes.iterdir()):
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
    """{imagen: array (n, 6) con [clase, confianza, x1, y1, x2, y2]} desde predictions.json de Ultralytics."""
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


def emparejar(gt, preds, conf_min, iou_min, imagenes=None):
    """(confianzas, aciertos 0/1, clase real o −1, clase predicha) de las detecciones con confianza ≥ conf_min."""
    confs, aciertos, reales, predichas = [], [], [], []
    for nombre in (imagenes if imagenes is not None else gt):
        p = preds.get(nombre)
        if p is None or len(p) == 0:
            continue
        p = p[p[:, 1] >= conf_min]
        p = p[np.argsort(-p[:, 1], kind="stable")]
        g = gt[nombre]
        libre = np.ones(len(g), dtype=bool)
        for det in p:
            ok, real = 0, -1
            if libre.any():
                idx = np.flatnonzero(libre)
                ious = iou_uno_contra_muchos(det[2:6], g[idx, 1:5])
                j = int(np.argmax(ious))
                if ious[j] >= iou_min:
                    libre[idx[j]] = False
                    real = int(g[idx[j], 0])
                    ok = int(det[0] == real)
            confs.append(det[1]); aciertos.append(ok); reales.append(real); predichas.append(int(det[0]))
    return (np.asarray(confs, float), np.asarray(aciertos, float), np.asarray(reales, int), np.asarray(predichas, int))


def ece(confs, aciertos, intervalos=15, rango=(0.0, 1.0)):
    if len(confs) == 0:
        return float("nan")
    bordes = np.linspace(rango[0], rango[1], intervalos + 1)
    b = np.clip(np.digitize(confs, bordes[1:-1], right=True), 0, intervalos - 1)
    return float(sum((b == k).sum() / len(confs) * abs(aciertos[b == k].mean() - confs[b == k].mean())
                     for k in range(intervalos) if (b == k).any()))


GT = cargar_gt(raiz_datos / DATA["test"], raiz_datos / DATA["test"].replace("images", "labels"))
print(f"Prueba: {len(GT)} imágenes, {sum(len(g) for g in GT.values())} cajas reales")
''')
code(r'''
E = EVAL["ece"]
filas = []
for _, r in oficiales.iterrows():
    c, a, *_ = emparejar(GT, cargar_predicciones(RAIZ / r["predicciones"]), E["conf_min"], E["iou_min"])
    filas.append({"modelo": r["modelo"], "formato": r["formato"], "precision": r["precision"],
                  "ECE_notebook": ece(c, a, E["intervalos"], tuple(E["rango"])), "ECE_oficial": r["ECE"]})
ece_tab = pd.DataFrame(filas)
dif = (ece_tab["ECE_notebook"] - ece_tab["ECE_oficial"]).abs()
print(f"ECE recalculado en {len(ece_tab)} modelos | diferencia máxima con metrics.csv: {dif.max():.6f}"
      " (metrics.csv guarda 5 decimales; un modelo sin detecciones ≥ 0.25 no tiene ECE definido)")
ece_tab.groupby(["formato", "precision"])[["ECE_notebook"]].mean().round(3)
''')
code(r'''
# Diagrama de fiabilidad: acierto frente a confianza por intervalo (la diagonal es la calibración perfecta)
fig, ejes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for eje, grupo in zip(ejes, ("base", "kd")):
    for prec, color in (("fp32", "#52514e"), ("int8", "#eb6834"), ("qat_int8", "#2a78d6")):
        r = oficiales[(oficiales["modelo"] == f"student_{grupo}_s0") & (oficiales["formato"] == "tensorrt")
                      & (oficiales["precision"] == prec)].iloc[0]
        c, a, *_ = emparejar(GT, cargar_predicciones(RAIZ / r["predicciones"]), E["conf_min"], E["iou_min"])
        bordes = np.linspace(0, 1, 16)
        b = np.clip(np.digitize(c, bordes[1:-1], right=True), 0, 14)
        x = [c[b == k].mean() for k in range(15) if (b == k).sum() >= 10]
        y = [a[b == k].mean() for k in range(15) if (b == k).sum() >= 10]
        eje.plot(x, y, "o-", color=color, ms=3, label=f"{prec} (ECE {ece(c, a):.3f})")
    eje.plot([0, 1], [0, 1], ls="--", color="#b5b4ae")
    eje.set_title(f"Alumno {grupo}, semilla 0 (TensorRT)")
    eje.set_xlabel("Confianza media del intervalo")
    eje.legend(fontsize=7, frameon=False)
ejes[0].set_ylabel("Tasa de aciertos")
plt.show()
''')

# =====================================================================================================================
md(r"""
## 5. Análisis por clase: matriz de confusión, precisión, *recall* y F1

Mismo punto de operación y mismo emparejamiento que el ECE (confianza ≥ 0.25, IoU ≥ 0.5). Cada detección emparejada
suma en la celda [clase real, clase predicha]; una detección sin pareja es una **falsa alarma** (fila *fondo*); una
caja real sin detección es un **daño no detectado** (columna *fondo*). Por clase: TP = diagonal, FP = resto de la
columna, FN = resto de la fila. Macro = promedio simple de las 4 clases.

*Control:* la diagonal de cada matriz debe ser exactamente el número de aciertos usados en el ECE.
""")
code(r'''
def matriz_confusion(gt, preds, nc, conf_min, iou_min):
    """Filas = clase real (+ fondo); columnas = clase predicha (+ fondo)."""
    _, _, reales, predichas = emparejar(gt, preds, conf_min, iou_min)
    m = np.zeros((nc + 1, nc + 1), dtype=int)
    for r, p in zip(reales, predichas):
        m[r if r >= 0 else nc, p] += 1                          # acierto, confusión o falsa alarma
    n_real = np.bincount(np.concatenate([g[:, 0].astype(int) for g in gt.values()]), minlength=nc)
    m[:nc, nc] = n_real - m[:nc, :nc].sum(axis=1)                # cajas reales no detectadas
    return m


def prf(m, nc):
    tp = np.diag(m)[:nc]
    p = tp / np.maximum(m[:, :nc].sum(axis=0), 1)
    r = tp / np.maximum(m[:nc, :].sum(axis=1), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    return p, r, f1


nc = len(CLASES)
filas, matrices = [], {}
for grupo in ("base", "kd"):
    for prec in ("fp32", "int8", "qat_int8"):
        suma = 0
        for s in STATS["semillas"]:
            r = m.loc[(f"student_{grupo}_s{s}", "tensorrt", prec)]
            mc = matriz_confusion(GT, cargar_predicciones(RAIZ / r["predicciones"]), nc, E["conf_min"], E["iou_min"])
            assert np.trace(mc[:nc, :nc]) == round(r["n_det_ece"] * r["acierto_medio_ece"])   # control con el ECE
            p, rc, f1 = prf(mc, nc)
            filas.append({"grupo": grupo, "metodo": prec, "semilla": s, **{f"R_{c}": x for c, x in zip(CLASES, rc)},
                          "P_macro": p.mean(), "R_macro": rc.mean(), "F1_macro": f1.mean(),
                          "no_detectados_%": 100 * mc[:nc, nc].sum() / mc[:nc, :].sum()})
            suma = suma + mc
        matrices[(grupo, prec)] = suma
print("Control superado: la diagonal de las 18 matrices coincide con los aciertos del ECE")
clases_tab = pd.DataFrame(filas).groupby(["grupo", "metodo"], sort=False).mean(numeric_only=True).drop(columns="semilla")
clases_tab.round(3)
''')
code(r'''
etiquetas = CLASES + ["fondo"]
fig, ejes = plt.subplots(2, 3, figsize=(11, 7))
for i, grupo in enumerate(("base", "kd")):
    for j, prec in enumerate(("fp32", "int8", "qat_int8")):
        mc = matrices[(grupo, prec)].astype(float)
        pct = np.divide(mc, mc.sum(axis=1, keepdims=True), out=np.zeros_like(mc), where=mc.sum(axis=1, keepdims=True) > 0)
        eje = ejes[i, j]
        eje.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for a in range(nc + 1):
            for b in range(nc + 1):
                if a == nc and b == nc:
                    continue
                eje.text(b, a, f"{int(mc[a, b])}\n{100 * pct[a, b]:.0f}%", ha="center", va="center", fontsize=6,
                         color="white" if pct[a, b] > 0.55 else "black")
        eje.set_xticks(range(nc + 1), etiquetas, fontsize=7); eje.set_yticks(range(nc + 1), etiquetas, fontsize=7)
        eje.set_title(f"{grupo} · {prec} (suma de 3 semillas)", fontsize=9)
        if j == 0:
            eje.set_ylabel("Clase real")
        if i == 1:
            eje.set_xlabel("Clase predicha")
plt.tight_layout()
plt.show()
''')

# =====================================================================================================================
md(r"""
## 6. *Bootstrap* pareado y contraste de hipótesis (D7)

**Diferencia D.** Para cada hipótesis se calcula una diferencia entre el alumno destilado (KD) y el base, **por
semilla** (base_s frente a KD_s) y luego se promedia sobre las 3 semillas. **D > 0 favorece siempre al alumno KD.**

**Incertidumbre.** Se remuestrean con reemplazo las imágenes de prueba B = 1 000 veces (semilla 42), con **los mismos
índices para todos los modelos**. En cada réplica se recalcula la mAP (con los aciertos exactos de Ultralytics y su
misma función `ap_per_class`, repitiendo cada imagen tantas veces como salió sorteada) y el ECE. La réplica 0 es la
muestra original y debe reproducir la mAP de Ultralytics.

**Decisión.** Confirmatorias (H3a, H3b, H4a, H4b, H5): valor p *bootstrap* centrado y corrección de Holm sobre las 5.
Exploratorias (H1, H2a, H2b, H4c, H4d): solo IC 95 %. H5 es de no inferioridad con margen δ = 0.010 e IC 90 %.

$$p_{\text{bilateral}} = \frac{1 + \#\{|D^*_b - \hat D| \ge |\hat D|\}}{B + 1}
\qquad p_{H5} = \frac{1 + \#\{D^*_b - \hat D \ge \hat D + \delta\}}{B + 1}$$
""")
code(r'''
from ultralytics.utils.metrics import ap_per_class

NOMBRES = sorted(GT)                                         # orden fijo de las imágenes de prueba
N_IMG = len(NOMBRES)
GT_IMG = np.concatenate([np.full(len(GT[n]), i) for i, n in enumerate(NOMBRES)])
GT_CLS = np.concatenate([GT[n][:, 0] for n in NOMBRES])
D10, D40 = CLASES.index("D10"), CLASES.index("D40")


class Modelo:
    """Detecciones de un modelo, emparejadas una sola vez por imagen, listas para remuestrear."""

    def __init__(self, pred_json: Path):
        z = np.load(pred_json.with_name("stats_por_imagen.npz"))   # aciertos exactos de Ultralytics (Fase 6)
        pos = {n: i for i, n in enumerate(NOMBRES)}
        self.img = np.array([pos[str(z["nombres"][k])] for k in z["img"]], dtype=int)
        self.conf, self.cls, self.tp = z["conf"], z["pred_cls"], z["tp"]
        preds = cargar_predicciones(pred_json)                       # pares (confianza, acierto) del ECE por imagen
        ei, ec, ea = [], [], []
        for i, n in enumerate(NOMBRES):
            c, a, *_ = emparejar(GT, preds, E["conf_min"], E["iou_min"], imagenes=[n])
            ei.append(np.full(len(c), i)); ec.append(c); ea.append(a)
        self.e_img, self.e_conf, self.e_ok = np.concatenate(ei), np.concatenate(ec), np.concatenate(ea)

    def metricas(self, conteo: np.ndarray) -> dict:
        """mAP y ECE con cada imagen repetida conteo[i] veces."""
        r = conteo[self.img]
        tp, conf, cls = np.repeat(self.tp, r, axis=0), np.repeat(self.conf, r), np.repeat(self.cls, r)
        _, _, p, rec, _, ap, clases, *_ = ap_per_class(tp, conf, cls, np.repeat(GT_CLS, conteo[GT_IMG]))
        re = conteo[self.e_img]
        return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()),
                "ECE": ece(np.repeat(self.e_conf, re), np.repeat(self.e_ok, re), E["intervalos"], tuple(E["rango"]))}


# Solo los modelos que intervienen en las hipótesis: 6 alumnos × {FP32, PTQ INT8, QAT INT8} en TensorRT
precs = [STATS["fp32"], STATS["ptq_int8"], STATS["qat_int8"]]
t0 = time.perf_counter()
mods = {(g, s, p): Modelo(RAIZ / m.loc[(f"student_{g}_s{s}", STATS["motor"], p), "predicciones"])
        for g in ("base", "kd") for s in STATS["semillas"] for p in precs}
print(f"{len(mods)} modelos preparados ({time.perf_counter() - t0:.0f} s)")

# Réplica 0 = muestra original: debe reproducir la mAP de Ultralytics (diferencia < 0.001)
uno = np.ones(N_IMG, dtype=int)
peor = max(abs(md.metricas(uno)["mAP50"] - m.loc[(f"student_{g}_s{s}", STATS["motor"], p), "mAP50"])
           for (g, s, p), md in mods.items())
print(f"Reproducción de la mAP de Ultralytics sin remuestreo: diferencia máxima {peor:.6f}")
''')
code(r'''
rng = np.random.default_rng(STATS["semilla"])
conteos = [uno] + [np.bincount(rng.integers(0, N_IMG, N_IMG), minlength=N_IMG) for _ in range(B)]

t0 = time.perf_counter()
vals = {}
for j, (k, md) in enumerate(mods.items()):
    res = [md.metricas(c) for c in conteos]
    vals[k] = {met: np.array([x[met] for x in res]) for met in res[0]}
    print(f"  {j + 1}/{len(mods)} {k}  ({time.perf_counter() - t0:.0f} s)")
''')
code(r'''
S, fp, ptq, qat = STATS["semillas"], STATS["fp32"], STATS["ptq_int8"], STATS["qat_int8"]
v = lambda g, s, p, met="mAP50": vals[(g, s, p)][met]            # distribución (réplica 0 = original)
perdida_ = lambda g, s, p: v(g, s, fp) - v(g, s, p)              # mAP FP32 − mAP cuantizado
dece = lambda g, s, p: v(g, s, p, "ECE") - v(g, s, fp, "ECE")    # deterioro del ECE al cuantizar

por_semilla = {
    "H1":  [v("kd", s, fp) - v("base", s, fp) for s in S],
    "H2a": [v("kd", s, ptq) - v("base", s, ptq) for s in S],
    "H2b": [v("kd", s, qat) - v("base", s, qat) for s in S],
    "H3a": [perdida_("base", s, ptq) - perdida_("kd", s, ptq) for s in S],
    "H3b": [perdida_("base", s, qat) - perdida_("kd", s, qat) for s in S],
    "H4a": [v("base", s, ptq, "ECE") - v("kd", s, ptq, "ECE") for s in S],
    "H4b": [v("base", s, qat, "ECE") - v("kd", s, qat, "ECE") for s in S],
    "H4c": [dece("base", s, ptq) - dece("kd", s, ptq) for s in S],
    "H4d": [dece("base", s, qat) - dece("kd", s, qat) for s in S],
    "H5":  [v("kd", s, ptq) - v("base", s, qat) for s in S],
}


def holm(p):
    """Corrección de Holm: p ordenados de menor a mayor, multiplicados por (m − rango), con máximo acumulado."""
    m_, orden, ajust, previo = len(p), np.argsort(p), [0.0] * len(p), 0.0
    for rango, i in enumerate(orden):
        previo = max(previo, min(1.0, (m_ - rango) * p[i]))
        ajust[i] = previo
    return ajust


delta, filas, dist = STATS["delta"], [], {}
for h, lista in por_semilla.items():
    meta = STATS["hipotesis"][h]
    d = np.mean(lista, axis=0)                     # promedio sobre semillas, réplica a réplica
    dist[h] = d
    d_obs, d_b = d[0], d[1:]
    if meta["contraste"] == "no_inferioridad":
        p, nivel = (1 + np.sum(d_b - d_obs >= d_obs + delta)) / (B + 1), STATS["ic_no_inferioridad"]
        signos = f"{sum(x[0] > -delta for x in lista)}/3 con D > −δ"
    else:
        p, nivel = (1 + np.sum(np.abs(d_b - d_obs) >= abs(d_obs))) / (B + 1), STATS["ic"]
        signos = f"{sum(x[0] > 0 for x in lista)}/3 a favor de KD"
    lo, hi = np.percentile(d_b, [100 * (1 - nivel) / 2, 100 * (1 + nivel) / 2])
    filas.append({"hipotesis": h, "pregunta": meta["pregunta"], "tipo": meta["tipo"], "D_obs": d_obs,
                  "IC_inf": lo, "IC_sup": hi, "nivel_IC": nivel,
                  "p_crudo": p if meta["tipo"] == "confirmatoria" else np.nan, "semillas": signos})
hip = pd.DataFrame(filas)
conf = hip["tipo"] == "confirmatoria"
hip.loc[conf, "p_holm"] = holm(hip.loc[conf, "p_crudo"].tolist())
hip["decision"] = np.where(~conf, "exploratoria (solo IC)",
                           np.where(hip["p_holm"] < STATS["alfa"], "rechaza H0", "no rechaza H0"))
hip.round(4)
''')
code(r'''
oficial_h = pd.read_csv(RES / "tables" / "hypothesis_tests.csv").set_index("hipotesis")
comp = hip.set_index("hipotesis")[["D_obs", "IC_inf", "IC_sup", "p_holm"]].join(
    oficial_h[["D_obs", "IC_inf", "IC_sup", "p_holm"]], rsuffix="_oficial")
dif = max((comp[c] - comp[f"{c}_oficial"]).abs().max() for c in ("D_obs", "IC_inf", "IC_sup"))
print(f"Diferencia máxima con hypothesis_tests.csv (D, IC): {dif:.6f}"
      + ("  → resultados idénticos (salvo redondeo a 5 decimales)" if B == STATS["B"] else
         f"  (B = {B} ≠ {STATS['B']}: los intervalos cambian)"))
comp.round(4)
''')
code(r'''
# Gráfico de bosque: D observado, intervalo y D de cada semilla
fig, ejes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [6, 4]})
for eje, hs, tit in ((ejes[0], ["H1", "H2a", "H2b", "H3a", "H3b", "H5"], "Diferencias de mAP@0.5"),
                     (ejes[1], ["H4a", "H4b", "H4c", "H4d"], "Diferencias de ECE")):
    for y, h in enumerate(reversed(hs)):
        r = hip.set_index("hipotesis").loc[h]
        sig = r["tipo"] == "confirmatoria" and r["p_holm"] < STATS["alfa"]
        eje.plot([r["IC_inf"], r["IC_sup"]], [y, y], color="#6a4ce2", lw=2)
        eje.plot(r["D_obs"], y, "o", color="#6a4ce2" if not sig else "#d03b3b", ms=7)
        eje.scatter([x[0] for x in por_semilla[h]], [y] * 3, s=12, facecolors="white", edgecolors="#6a4ce2", zorder=3)
        if r["tipo"] == "confirmatoria":
            eje.annotate(f"p Holm {r['p_holm']:.3f}", (1.0, y), xycoords=("axes fraction", "data"),
                         xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    eje.axvline(0, color="#52514e", lw=0.8)
    if "H5" in hs:
        eje.axvline(-delta, color="#52514e", lw=0.8, ls="--")
    eje.set_yticks(range(len(hs)), list(reversed(hs)))
    eje.set_title(tit, fontsize=9)
    eje.set_xlabel("D  (← favorece al base · favorece al KD →)")
fig.suptitle(f"Hipótesis en {DATASET} (punto: D; barra: IC 95 %, H5: IC 90 %; círculos: cada semilla)", fontsize=9)
plt.tight_layout()
plt.show()
''')

# =====================================================================================================================
md(r"""
## 7. Resumen

Al terminar, cada sección imprimió su comparación con los resultados oficiales del repositorio:

| Sección | Qué se comprobó |
|---|---|
| 1. Datos | Los conteos por clase y partición coinciden con `dataset_stats.csv` |
| 2. Modelos | La huella SHA-256 de cada motor evaluado coincide con `engines.csv` |
| 3. Evaluación | La mAP de cada modelo evaluado coincide con `metrics.csv`; el `.pt` FP32 coincide con TensorRT FP32 |
| 4. ECE | El ECE recalculado coincide con `metrics.csv` |
| 5. Por clase | La diagonal de cada matriz de confusión coincide con los aciertos del ECE |
| 6. Hipótesis | La réplica 0 reproduce la mAP de Ultralytics y, con B = 1 000, D, IC y p coinciden con `hypothesis_tests.csv` |

Para la otra réplica del estudio, cambiar `DATASET` en la sección 0 y volver a ejecutar todo el notebook. La
interpretación de los resultados está en `README.md`, `presentacion_final.md` y el paper.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = celdas
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (yolokd)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
destino = Path(__file__).with_name("pruebas_modelos.ipynb")
nbf.write(nb, destino)
print(f"{destino} ({len(celdas)} celdas)")
