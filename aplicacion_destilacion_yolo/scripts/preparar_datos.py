"""Prepara los datos de la aplicación web a partir del repositorio del proyecto (no evalúa ni entrena nada).

Genera, dentro de aplicacion_destilacion_yolo/:
  public/modelos/{dataset}/{modelo}.onnx   ONNX FP32 de los 12 alumnos (6 India + 6 Japón), copiados de runs/
  data/modelos.json                        manifiesto: id, dataset, grupo, semilla, url, bytes, sha256, métricas
  data/resumen.json                        métricas oficiales (metrics.csv), eficiencia, hipótesis y datos por clase
  public/galeria/{dataset}/*.jpg           ≥ 30 fotos de prueba (las de más aciertos)
  data/galeria.json                        por foto: tamaño, cajas reales y predicciones oficiales de los 6 alumnos
  public/figuras/*.png                     figuras de presentacion_final.md (results/figures/presentacion_final/)

Selección de la galería (regla fija): F1 por imagen = 2·aciertos / (detecciones + cajas reales), con confianza ≥ 0.25 e
IoU ≥ 0.5 (mismo emparejamiento que el ECE), promediado sobre los 6 alumnos TensorRT FP32 de su dataset; solo imágenes
con ≥ 2 cajas reales. Primero las mejores de cada clase (para que aparezcan las 4) y luego las de mayor F1.

Uso (en WSL, con el venv del proyecto, desde la raíz del repositorio):
    python aplicacion_destilacion_yolo/scripts/preparar_datos.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
APP = RAIZ / "aplicacion_destilacion_yolo"
DATASETS = {"india": "India", "japan": "Japón"}
ALUMNOS = [f"student_{g}_s{s}" for g in ("base", "kd") for s in (0, 1, 2)]
POR_DATASET = 15          # fotos por dataset (30 en total)
MIN_CAJAS = 2
POR_CLASE = 3             # mejores fotos que contienen cada clase, antes de completar por F1
CONF, IOU = 0.25, 0.5


def conf_dir(ds: str) -> Path:
    return RAIZ / "configs" if ds == "india" else RAIZ / "configs" / "japan"


def res_dir(ds: str) -> Path:
    return RAIZ / "results" if ds == "india" else RAIZ / "results" / "japan"


def leer_csv(ruta: Path) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        v = float(x)
        return None if np.isnan(v) else round(v, 5)
    except (TypeError, ValueError):
        return x if x not in ("", None) else None


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ cajas reales y emparejamiento (como el ECE)

def cargar_gt(dir_img: Path, dir_etq: Path) -> dict:
    gt = {}
    for img in sorted(dir_img.glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        filas = []
        etq = dir_etq / f"{img.stem}.txt"
        if etq.exists():
            for l in etq.read_text().splitlines():
                if l.strip():
                    c, cx, cy, bw, bh = map(float, l.split())
                    filas.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        gt[img.stem] = {"cajas": np.array(filas).reshape(-1, 5), "w": w, "h": h, "ruta": img}
    return gt


def cargar_pred(ruta: Path) -> dict:
    p = defaultdict(list)
    for d in json.loads(ruta.read_text()):
        if d["score"] >= CONF:
            x, y, w, h = d["bbox"]
            p[str(d["image_id"])].append([d["category_id"] - 1, d["score"], x, y, x + w, y + h])
    return {k: np.array(v) for k, v in p.items()}


def iou(c, cs):
    x1 = np.maximum(c[0], cs[:, 0]); y1 = np.maximum(c[1], cs[:, 1])
    x2 = np.minimum(c[2], cs[:, 2]); y2 = np.minimum(c[3], cs[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / np.maximum(a(c) + a(cs) - inter, 1e-12)


def aciertos(g: np.ndarray, p: np.ndarray) -> int:
    if len(p) == 0 or len(g) == 0:
        return 0
    p = p[np.argsort(-p[:, 1], kind="stable")]
    libre, ok = np.ones(len(g), bool), 0
    for d in p:
        if libre.any():
            idx = np.flatnonzero(libre)
            ious = iou(d[2:6], g[idx, 1:5])
            j = int(np.argmax(ious))
            if ious[j] >= IOU:
                libre[idx[j]] = False
                ok += int(d[0] == g[idx[j], 0])
    return ok


# ------------------------------------------------------------------ principal

def copiar_figuras() -> None:
    """Copia las figuras de presentacion_final.md (PNG) a public/figuras/ para la página de resumen."""
    origen = RAIZ / "results" / "figures" / "presentacion_final"
    destino = APP / "public" / "figuras"
    destino.mkdir(parents=True, exist_ok=True)
    pngs = sorted(origen.glob("*.png"))
    for f in pngs:
        shutil.copy2(f, destino / f.name)
    print(f"public/figuras/: {len(pngs)} figuras de {origen.relative_to(RAIZ)}")


def main() -> None:
    modelos, galeria, resumen = [], [], {"datasets": {}}
    for ds, etq in DATASETS.items():
        ev = yaml.safe_load(open(conf_dir(ds) / "eval.yaml", encoding="utf-8"))
        data = yaml.safe_load(open(RAIZ / ev["data"], encoding="utf-8"))
        clases = [data["names"][i] for i in sorted(data["names"])]
        met = leer_csv(RAIZ / ev["tablas"]["metricas"])
        idx = {(r["modelo"], r["formato"], r["precision"]): r for r in met}
        exp_dir = RAIZ / "runs" / "exports" if ds == "india" else RAIZ / "runs" / "japan" / "exports"

        # 1. Modelos ONNX FP32 de los alumnos
        destino = APP / "public" / "modelos" / ds
        destino.mkdir(parents=True, exist_ok=True)
        for m in ALUMNOS:
            origen = exp_dir / f"{m}_tensorrt_fp32" / "best.onnx"
            archivo = destino / f"{m}.onnx"
            shutil.copy2(origen, archivo)
            r = idx[(m, "tensorrt", "fp32")]
            grupo, semilla = m.split("_")[1], int(m[-1])
            modelos.append({
                "id": f"{ds}-{m}", "dataset": ds, "datasetEtiqueta": etq, "modelo": m, "grupo": grupo,
                "semilla": semilla, "nombre": f"{'Destilado (KD)' if grupo == 'kd' else 'Base'} · semilla {semilla}",
                "url": f"/modelos/{ds}/{m}.onnx", "bytes": archivo.stat().st_size, "sha256": sha256(archivo),
                "entrada": 640, "clases": clases,
                "metricas": {k: num(r[k]) for k in ("mAP50", "mAP50_95", "AP50_D40", "P", "R", "ECE")},
            })
        print(f"{etq}: 6 modelos ONNX copiados")

        # 2. Resumen: métricas oficiales de todos los formatos de los alumnos (y el maestro como referencia)
        filas = [{"modelo": r["modelo"], "grupo": r["grupo"], "semilla": int(r["semilla"]), "formato": r["formato"],
                  "precision": r["precision"], **{k: num(r[k]) for k in (
                      "mAP50", "mAP50_95", "AP50_D00", "AP50_D10", "AP50_D20", "AP50_D40", "P", "R", "ECE")}}
                 for r in met]
        efic = leer_csv(res_dir(ds) / "tables" / "efficiency.csv")
        eficiencia = [{"modelo": r["modelo"], "formato": r["formato"], "precision": r["precision"],
                       "dispositivo": r["dispositivo"], "MB": num(r["MB"]), "latencia_ms": num(r["inferencia_ms_media"]),
                       "fps": num(r["fps"])} for r in efic]
        hip = [{k: num(r[k]) if k in ("D_obs", "IC_inf", "IC_sup", "nivel_IC", "p_crudo", "p_holm") else r[k]
                for k in ("hipotesis", "pregunta", "tipo", "contraste", "estadistico", "D_obs", "IC_inf", "IC_sup",
                          "nivel_IC", "p_crudo", "p_holm", "decision", "signos_por_semilla", "D_por_semilla")}
               for r in leer_csv(res_dir(ds) / "tables" / "hypothesis_tests.csv")]
        stats = [{"split": r["split"], "clase": r["clase"], "imagenes": int(r["imagenes"]),
                  "instancias": int(r["instancias"])} for r in leer_csv(res_dir(ds) / "tables" / "dataset_stats.csv")]
        prf = leer_csv(res_dir(ds) / "tables" / "analisis_clases" / "prf_resumen.csv")
        prf = [{"grupo": r["grupo"], "metodo": r["metodo"], "clase": r["clase"],
                **{k: num(r[f"{k}_media"]) for k in ("P", "R", "F1")}} for r in prf]
        resumen["datasets"][ds] = {"etiqueta": etq, "clases": clases, "metricas": filas, "eficiencia": eficiencia,
                                   "hipotesis": hip, "particion": stats, "porClase": prf}

        # 3. Galería: fotos de prueba con más aciertos de los 6 alumnos
        raiz = Path(data["path"])
        gt = cargar_gt(raiz / data["test"], raiz / data["test"].replace("images", "labels"))
        preds = {m: cargar_pred(RAIZ / idx[(m, "tensorrt", "fp32")]["predicciones"]) for m in ALUMNOS}
        puntaje = {}
        for n, g in gt.items():
            if len(g["cajas"]) < MIN_CAJAS:
                continue
            f1 = [2 * aciertos(g["cajas"], preds[m].get(n, np.zeros((0, 6)))) /
                  (len(preds[m].get(n, [])) + len(g["cajas"])) for m in ALUMNOS]
            puntaje[n] = float(np.mean(f1))
        orden = sorted(puntaje, key=lambda n: (-puntaje[n], n))
        elegidas = []
        for c in range(len(clases)):
            con_c = [n for n in orden if (gt[n]["cajas"][:, 0] == c).any() and n not in elegidas]
            elegidas += con_c[:POR_CLASE]
        elegidas += [n for n in orden if n not in elegidas][:POR_DATASET - len(elegidas)]
        elegidas = sorted(elegidas[:POR_DATASET], key=lambda n: (-puntaje[n], n))
        dir_gal = APP / "public" / "galeria" / ds
        dir_gal.mkdir(parents=True, exist_ok=True)
        for n in elegidas:
            g = gt[n]
            shutil.copy2(g["ruta"], dir_gal / g["ruta"].name)
            galeria.append({
                "id": n, "dataset": ds, "url": f"/galeria/{ds}/{g['ruta'].name}", "ancho": g["w"], "alto": g["h"],
                "f1Promedio": round(puntaje[n], 3),
                "cajasReales": [[int(b[0])] + [round(float(x), 1) for x in b[1:]] for b in g["cajas"]],
                "prediccionesOficiales": {m: [[int(b[0]), round(float(b[1]), 3)] + [round(float(x), 1) for x in b[2:]]
                                              for b in preds[m].get(n, [])] for m in ALUMNOS},
            })
        print(f"{etq}: {len(elegidas)} fotos (F1 medio {np.mean([puntaje[n] for n in elegidas]):.2f}; "
              f"clases presentes {sorted({clases[int(c)] for n in elegidas for c in gt[n]['cajas'][:, 0]})})")

    copiar_figuras()
    (APP / "data").mkdir(exist_ok=True)
    for nombre, obj in (("modelos", modelos), ("galeria", galeria), ("resumen", resumen)):
        (APP / "data" / f"{nombre}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(m["bytes"] for m in modelos) / 2**20
    print(f"data/: modelos.json ({len(modelos)} modelos, {total:.0f} MB), galeria.json ({len(galeria)} fotos), resumen.json")


if __name__ == "__main__":
    main()
