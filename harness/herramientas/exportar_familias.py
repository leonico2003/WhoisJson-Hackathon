"""Guarda las predicciones de test de cada familia del predictor (Hiroshi, Joaquín y mezcla 50/50).

    python -m harness.herramientas.exportar_familias --data data --modelos models --salida runs/familias

Escribe familias.npz con arrays (264, 70, 35, 4) en el orden de horas puntuadas del test y
submission_mezcla.csv, que debe coincidir con el envío de 0,51211.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.predictor import DownscalingPredictor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--modelos", type=Path, default=Path("models"))
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with np.load(a.data / "test.npz") as archive:
        x, times = archive["X"], archive["times"].astype(str)
    scored = np.flatnonzero(np.array([int(t[-2:]) % 3 == 0 for t in times]))
    predictor = DownscalingPredictor(a.modelos, a.data / "static.npz", a.device)
    out = {k: np.zeros((len(scored), 70, 35, 4), dtype=np.float64) for k in ("mezcla", "hiroshi", "joaquin")}
    where = {int(i): j for j, i in enumerate(scored)}
    for start in range(0, len(times), 64):
        stop, context = min(start + 64, len(times)), max(0, start - 6)
        r = predictor.predict(x[context:stop], times[context:stop], start - context, incluir_componentes=True)
        for i in range(start, stop):
            if i in where:
                for key, field in (("mezcla", "Y"), ("hiroshi", "hiroshi"), ("joaquin", "joaquin")):
                    out[key][where[i]] = r[field][i - start]
        print(f"{stop}/{len(times)}", flush=True)
    np.savez_compressed(a.salida / "familias.npz", times=times[scored], **out)
    print("listo", a.salida)


if __name__ == "__main__":
    main()
