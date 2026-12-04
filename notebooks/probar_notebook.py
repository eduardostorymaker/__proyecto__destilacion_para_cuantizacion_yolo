"""Ejecuta las celdas de código de pruebas_modelos.ipynb como un script (sin Jupyter), para validarlo.

Uso (en WSL, con el venv del proyecto, desde notebooks/):
    python probar_notebook.py india muestra 1000
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

args = sys.argv[1:] + ["india", "muestra", "1000"][len(sys.argv) - 1:]
dataset, evaluar, b = args[:3]
nb = json.loads(Path(__file__).with_name("pruebas_modelos.ipynb").read_text(encoding="utf-8"))
codigo = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
codigo[0] = codigo[0].replace('DATASET = "india"', f'DATASET = "{dataset}"') \
                     .replace('EVALUAR = "muestra"', f'EVALUAR = "{evaluar}"').replace("B = 1000", f"B = {b}")
ambito = {}
for i, c in enumerate(codigo):
    print(f"\n######## celda de código {i + 1}/{len(codigo)}", flush=True)
    exec(compile(c, f"celda_{i + 1}", "exec"), ambito)
for nombre in ("resumen", "clases_tab", "hip", "comp"):
    print(f"\n==== {nombre}\n", ambito[nombre].round(4).to_string(), flush=True)
