"""Exploratorio de D4: sensibilidad de la PTQ INT8 al conjunto de calibración.

Para cada semilla de configs/sensibilidad_calib.yaml:
  1. Genera un conjunto de calibración de 500 imágenes de TRAIN con las mismas reglas que prepare_dataset.py
     (estratificación iterativa sobre presencia de clases + fondo, ajuste a 500 con imágenes de fondo). Antes,
     comprueba que la semilla original (42) reproduce exactamente data/splits/calib.txt.
  2. Exporta base_s0 y kd_s0 a INT8 (TensorRT implícita y OpenVINO/NNCF) calibrando con ese conjunto, con el mismo
     exportador y parámetros de la Fase 5, y registra cada modelo con su huella SHA-256.
  3. Evalúa en test con el protocolo D6 (mismo código que la Fase 6) y calcula ΔmAP = FP32 − INT8 dentro del mismo
     motor, con el FP32 de results/metrics.csv.
El conjunto 42 no se recalcula: sus resultados son los de la Fase 6 (results/metrics.csv). Reanudable.

Uso (desde la raíz del proyecto, en WSL):
    python -m src.quant.sensibilidad_calib
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.data.prepare_dataset import dividir, escribir_yaml, matriz_presencia
from src.eval.ece import cargar_gt
from src.eval.evaluate import evaluar
from src.quant.engine_layers import contar_capas
from src.quant.engines_registry import leer, registrar, verificar
from src.quant.export_all import exportar, verificar_calibracion
from src.utils.config import cargar_yaml, resolver_ruta
from src.utils.dataset import agregar_argumento, ruta_config


def seleccionar_calibracion(train: list[str], dir_etq: Path, n_clases: int, n: int, semilla: int) -> list[str]:
    """Misma regla que prepare_dataset.py: estratificación iterativa dentro de train y ajuste con fondo."""
    imgs = []
    for nombre in train:
        etq = dir_etq / Path(nombre).with_suffix(".txt")
        lineas = etq.read_text(encoding="utf-8").split("\n") if etq.exists() else []
        imgs.append(SimpleNamespace(cajas=[(int(l.split()[0]),) for l in lineas if l.strip()]))
    y = matriz_presencia(imgs, n_clases)
    _, idx = dividir(np.arange(len(imgs)), y, n, semilla)
    rng = np.random.default_rng(semilla)
    fondo = y[:, -1] == 1
    ajuste = len(idx) - n
    if ajuste > 0:
        idx = np.setdiff1d(idx, rng.choice(idx[fondo[idx]], ajuste, replace=False))
    elif ajuste < 0:
        idx = np.union1d(idx, rng.choice(np.setdiff1d(np.flatnonzero(fondo), idx), -ajuste, replace=False))
    calib = sorted(train[i] for i in idx)
    assert len(calib) == n
    return calib


def leer_lista(ruta: Path) -> list[str]:
    return [l.strip() for l in open(ruta, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    agregar_argumento(ap)
    a = ap.parse_args()
    cfg = cargar_yaml(a.config or ruta_config("sensibilidad_calib.yaml", a.dataset))
    dp, q, ev = (cargar_yaml(cfg[k]) for k in ("data_prep", "quant_config", "eval_config"))
    yolo_dir, splits_dir = resolver_ruta(dp["yolo_dir"]), resolver_ruta(dp["splits_dir"])
    nombres_cls = dict(enumerate(dp["clases"]))
    train = sorted(leer_lista(splits_dir / "train.txt"))
    dir_etq = yolo_dir / "labels" / "train"

    # 1. Conjuntos de calibración (primero se comprueba que la regla reproduce el original)
    original = seleccionar_calibracion(train, dir_etq, len(nombres_cls), cfg["n_imagenes"], cfg["semilla_original"])
    if original != sorted(leer_lista(splits_dir / "calib.txt")):
        raise RuntimeError("La regla de selección no reproduce data/splits/calib.txt: revisar antes de seguir")
    print(f"Regla verificada: la semilla {cfg['semilla_original']} reproduce data/splits/calib.txt", flush=True)
    conjuntos = {cfg["semilla_original"]: set(original)}
    yamls = {}
    for s in cfg["semillas"]:
        calib = seleccionar_calibracion(train, dir_etq, len(nombres_cls), cfg["n_imagenes"], s)
        conjuntos[s] = set(calib)
        (splits_dir / f"calib_s{s}.txt").write_text("\n".join(calib) + "\n", encoding="utf-8")
        (yolo_dir / f"calib_s{s}.txt").write_text(
            "\n".join(str(yolo_dir / "images" / "train" / n) for n in calib) + "\n", encoding="utf-8")
        yamls[s] = resolver_ruta(f"configs/calib_s{s}.yaml")
        escribir_yaml(yamls[s], {"path": str(yolo_dir), "train": f"calib_s{s}.txt", "val": f"calib_s{s}.txt",
                                 "names": nombres_cls},
                      "# Generado por src/quant/sensibilidad_calib.py — no editar a mano.\n"
                      f"# Calibración INT8 alternativa (semilla {s}): 500 imágenes del split TRAIN.\n")
        verificar_calibracion(yamls[s], dp["splits_dir"])
        comunes = len(conjuntos[s] & conjuntos[cfg["semilla_original"]])
        print(f"Conjunto {s}: 500 imágenes de train; {comunes} en común con el original", flush=True)

    # 2-3. Exportación, registro y evaluación
    d = cargar_yaml(ev["data"])
    raiz = Path(d["path"])
    gt = cargar_gt(raiz / d[ev["split"]], raiz / d[ev["split"]].replace("images", "labels"))
    cfg_ev = dict(ev) | {"salida": cfg["salida_eval"]}
    metricas = {(r["modelo"], r["formato"], r["precision"]): r
                for r in csv.DictReader(open(resolver_ruta(ev["tablas"]["metricas"]), encoding="utf-8"))}
    registro = leer()
    capas_orig = {r["modelo"]: r["pct_computo_INT8"]   # engines INT8 de la Fase 5 (calibración original)
                  for r in csv.DictReader(open(resolver_ruta(q["tablas"]["capas_engine"]), encoding="utf-8"))}
    tabla = resolver_ruta(cfg["tabla"])
    previas = {(r["modelo"], r["formato"], r["semilla_calib"]): r
               for r in (csv.DictReader(open(tabla, encoding="utf-8")) if tabla.exists() else [])}

    filas = []
    for modelo in cfg["modelos"]:
        for formato in cfg["formatos"]:
            ref = metricas[(modelo, formato, "fp32")]
            orig = metricas[(modelo, formato, "int8")]
            for s in [cfg["semilla_original"]] + cfg["semillas"]:
                clave = (modelo, formato, str(s))
                if clave in previas:
                    filas.append(previas[clave])
                    continue
                if s == cfg["semilla_original"]:
                    r, pct = orig, capas_orig.get(modelo, "") if formato == "tensorrt" else ""
                else:
                    prec = f"int8_c{s}"
                    destino = resolver_ruta(cfg["salida"]) / f"{modelo}_{formato}_{prec}"
                    hecho = [k for k in registro if k.startswith(str(destino.relative_to(resolver_ruta("."))))]
                    if hecho:
                        ruta = resolver_ruta(hecho[0])
                    else:
                        print(f">> exportando {modelo} {formato} INT8 con calibración {s}", flush=True)
                        ruta, seg, _ = exportar(resolver_ruta(q["modelos"][modelo]), destino, formato, "int8",
                                                q["exportacion"], yamls[s])
                        registrar(modelo, formato, prec, ruta)
                        print(f"   OK {ruta.name} ({seg:.0f} s)", flush=True)
                    verificar(ruta)
                    pct = contar_capas(ruta)["pct_computo_INT8"] if formato == "tensorrt" else ""
                    print(f">> evaluando {modelo} {formato} {prec}", flush=True)
                    r = evaluar(cfg_ev, modelo, formato, prec, ruta, gt)
                f = lambda x, k: float(x[k])  # noqa: E731
                fila = {"modelo": modelo, "formato": formato, "semilla_calib": s,
                        "comunes_con_original": len(conjuntos[s] & conjuntos[cfg["semilla_original"]]),
                        "mAP50": round(f(r, "mAP50"), 5), "mAP50_95": round(f(r, "mAP50_95"), 5),
                        "AP50_D40": round(f(r, "AP50_D40"), 5), "ECE": r["ECE"],
                        "dmAP50": round(f(ref, "mAP50") - f(r, "mAP50"), 5),
                        "dmAP50_95": round(f(ref, "mAP50_95") - f(r, "mAP50_95"), 5),
                        "dAP50_D40": round(f(ref, "AP50_D40") - f(r, "AP50_D40"), 5),
                        "pct_computo_INT8": pct}
                filas.append(fila)
                print(f"   {modelo} {formato} calib {s}: mAP50 {fila['mAP50']}  ΔmAP50 {fila['dmAP50']:+}  "
                      f"ECE {fila['ECE']}", flush=True)
                tabla.parent.mkdir(parents=True, exist_ok=True)
                with open(tabla, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(filas[0]))
                    w.writeheader()
                    w.writerows(filas)

    # Resumen: variación del ΔmAP entre los 3 conjuntos y diferencia base − KD por conjunto
    print("\n=== Variación del ΔmAP@0.5 entre los conjuntos de calibración")
    for formato in cfg["formatos"]:
        for modelo in cfg["modelos"]:
            xs = [float(x["dmAP50"]) for x in filas if x["modelo"] == modelo and x["formato"] == formato]
            print(f"{formato:9s} {modelo:16s} ΔmAP50 por conjunto {xs}  rango {max(xs) - min(xs):.4f}  "
                  f"d.e. {st.stdev(xs):.4f}")
        for s in [cfg["semilla_original"]] + cfg["semillas"]:
            dm = {x["modelo"]: float(x["dmAP50"]) for x in filas
                  if x["formato"] == formato and int(x["semilla_calib"]) == s}
            print(f"{formato:9s} calib {s}: ΔmAP base − ΔmAP KD = {dm['student_base_s0'] - dm['student_kd_s0']:+.4f}")
    print(f"\nTabla: {tabla}")


if __name__ == "__main__":
    main()
