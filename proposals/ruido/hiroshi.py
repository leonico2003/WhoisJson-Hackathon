"""Reentrena la familia del notebook usando solo train y estáticos oficiales."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "codigo_equipo"
REPO = ROOT.parents[1]
sys.path.insert(0, str(SOURCE))
try:
    import lightgbm
except ImportError:
    deps = Path.home() / "Documents/Codex/2026-12-06/archivos-y-rutas-en-la-computadora/work/python_deps"
    sys.path.append(str(deps))
    import lightgbm

import numpy as np
import torch
from reanudar_hiroshi import complete_group, with_resume
from harness.herramientas.hiroshi_corte import CORTES, FINAL, INYECCION

fold = sys.argv[1]
cutoff = CORTES[fold]
canonical = ROOT / ("hiroshi_" + fold)
dest = canonical
if (canonical / "times.npy").is_file() and (canonical / "pred.npy").is_file():
    print("Corte ya terminado", fold)
    sys.exit(0)
if (canonical / "models").is_dir() and any((canonical / "models").iterdir()):
    dest = canonical / "reintentos" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
if not torch.cuda.is_available():
    raise RuntimeError("GPU no disponible")
os.environ.update(REPO_DIR=str(SOURCE), DATA_DIR=str(REPO / "data"),
                  SALIDA_ENTREGA=str(dest), CORTE_DESDE=cutoff, QUICK="0")
cells = json.loads((SOURCE / "train/submission_notebook.ipynb").read_text(encoding="utf-8"))["cells"]
# Sustituir la lectura de test por la partición temporal del train antes de cualquier ajuste.
context = {"__name__": "__main__", "cached_group": lambda name, seeds: complete_group(canonical, name, seeds)}
for i in [2, 4, 6, 8]:
    code = "".join(cells[i]["source"])
    if i == 2:
        if (dest / "models").is_dir() and not any((dest / "models").iterdir()):
            code = code.replace("MODELS_DIR.mkdir(parents=True, exist_ok=False)", "MODELS_DIR.mkdir(parents=True, exist_ok=True)")
        load_test = 'te = np.load(find_data("test.npz"))'
        test_arrays = 'Xte, tte = te["X"].astype(np.float32), te["times"].astype(str)'
        if code.count(load_test) != 1 or code.count(test_arrays) != 1:
            raise RuntimeError("Cambió la celda de datos")
        code = code.replace(load_test, "").replace(test_arrays, INYECCION)
    if i == 8:
        code = with_resume(code)
    exec(compile(code, f"notebook_celda_{i}", "exec"), context)
    if i == 2:
        assert np.all(context["ttr"] < cutoff) and np.all(context["tte"] >= cutoff)
        assert not np.intersect1d(context["ttr"], context["tte"]).size
exec(compile(FINAL, "hiroshi_corte_final", "exec"), context)


if dest != canonical:
    # Publicar times al final: el controlador lo usa como marca de corte terminado.
    for filename in ["pred.npy", "times.npy"]:
        (dest / filename).replace(canonical / filename)
