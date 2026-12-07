"""Arma un submission.zip a partir de predicciones de test con pesos fijos.

    python -m harness.herramientas.armar_envio --salida runs/envios/v1 \
        --entrada runs/familias/familias.npz:hiroshi 0.5 --entrada runs/alumno/v1/test.npy 0.5

Cada entrada es un .npy (792, 70, 35, 4) con todas las horas de test, o `archivo.npz:campo` con `times`
y el campo en las horas puntuadas. RH se acota a [0, 100]. Escribe submission.csv/.zip y envio.json con
diferencias entre entradas.
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from train.cnn import submission_frame

OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])


def load(spec, tt):
    if spec.endswith(".csv"):
        frame = pd.read_csv(spec, dtype={"id": str})
        parts = frame["id"].str.split("_", expand=True)
        ti = pd.Index(tt).get_indexer(parts[0])
        out = np.full((len(tt), 70, 35, 4), np.nan)
        out[ti, parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()] = frame[["RH", "T", "U", "V"]].to_numpy()
        return out
    if ":" in spec and spec.split(":")[0].endswith(".npz"):
        path, field = spec.rsplit(":", 1)
        with np.load(path) as archive:
            mt, values = archive["times"].astype(str), archive[field].astype(np.float64)
        out = np.full((len(tt), 70, 35, 4), np.nan)
        pos = {t: i for i, t in enumerate(tt)}
        for t, v in zip(mt, values):
            out[pos[t]] = v
        return out
    return np.load(spec).astype(np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entrada", nargs=2, action="append", metavar=("ARCHIVO", "PESO"), required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.data / "test.npz") as archive:
        tt = archive["times"].astype(str)
    scored = np.array([int(t[-2:]) % 3 == 0 for t in tt])
    preds = [load(f, tt) for f, _ in a.entrada]
    w = np.array([float(x) for _, x in a.entrada])
    w = w / w.sum()
    total = sum(wi * pi for wi, pi in zip(w, preds))
    total[~scored] = 0.0
    total[..., 0] = np.clip(total[..., 0], 0, 100)
    sample = pd.read_csv(a.data / "sample_submission.csv", dtype={"id": str})
    frame = submission_frame(sample, total.astype(np.float32), tt)
    a.salida.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.salida / "submission.csv", index=False, float_format="%.3f")
    with zipfile.ZipFile(a.salida / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(a.salida / "submission.csv", "submission.csv")
    diffs = {}
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            d = preds[i][scored] - preds[j][scored]
            diffs[f"{i}-{j}"] = (np.sqrt((d ** 2).mean((0, 1, 2))) / OFFICIAL).round(4).tolist()
    (a.salida / "envio.json").write_text(json.dumps(
        {"entradas": [f for f, _ in a.entrada], "pesos": w.round(4).tolist(),
         "diferencia_rms_en_escala_oficial": diffs}, indent=2), encoding="utf-8")
    print(len(frame), "filas ->", a.salida / "submission.zip", json.dumps(diffs))


if __name__ == "__main__":
    main()
