"""Referencia para validar la inferencia de la aplicación: para algunas fotos de la galería, guarda el tensor de entrada
exacto de Ultralytics (letterbox 640) y las detecciones de Ultralytics con el mismo ONNX (conf 0.25, IoU 0.7).
Luego scripts/validar_inferencia.mjs ejecuta ese ONNX con ONNX Runtime Web y el posprocesado de lib/yolo.ts y compara.

Uso (en WSL, con el venv del proyecto, desde la raíz del repositorio):
    python aplicacion_destilacion_yolo/scripts/referencia_python.py
"""

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

APP = Path(__file__).resolve().parents[1]
SALIDA = APP / "scripts" / "validacion"
SALIDA.mkdir(parents=True, exist_ok=True)
galeria = json.loads((APP / "data" / "galeria.json").read_text(encoding="utf-8"))
casos = []
for ds in ("india", "japan"):
    fotos = [f for f in galeria if f["dataset"] == ds][:3]
    for modelo in ("student_kd_s0", "student_base_s1"):
        onnx = APP / "public" / "modelos" / ds / f"{modelo}.onnx"
        yolo = YOLO(str(onnx), task="detect")
        for f in fotos:
            img = cv2.imread(str(APP / "public" / f["url"].lstrip("/")))
            lb = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=img)
            x = lb[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0      # BGR → RGB, CHW, [0, 1]
            nombre = f"{ds}_{modelo}_{f['id']}"
            np.ascontiguousarray(x).tofile(SALIDA / f"{nombre}.bin")
            r = yolo.predict(img, imgsz=640, conf=0.25, iou=0.7, verbose=False)[0]
            cajas = [[int(c), float(s), *map(float, b)] for c, s, b in
                     zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
            casos.append({"nombre": nombre, "onnx": str(onnx.relative_to(APP)), "ancho": f["ancho"], "alto": f["alto"],
                          "ultralytics": cajas})
            print(f"{nombre}: {len(cajas)} detecciones de Ultralytics")
(SALIDA / "casos.json").write_text(json.dumps(casos, indent=1), encoding="utf-8")
