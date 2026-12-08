"""Exporta el pronóstico de la app sobre el test oficial y compara referencias por ID."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.predictor import DownscalingPredictor
from proposals.blend.mezclar import VARIABLES, ROWS


def exportar(data, modelos, out, device="cuda", referencias=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with np.load(data / "test.npz") as archive:
        x, times = archive["X"], archive["times"].astype(str)
    sample = pd.read_csv(data / "sample_submission.csv", usecols=["id"], dtype=str)
    parts = sample["id"].str.split("_", expand=True)
    ti = pd.Index(times).get_indexer(parts[0])
    ri, ci = parts[1].astype(int).to_numpy(), parts[2].astype(int).to_numpy()
    if (len(sample) != ROWS or sample.id.duplicated().any() or (ti < 0).any()
            or ((ri < 0) | (ri >= 70) | (ci < 0) | (ci >= 35)).any()
            or (np.array([int(s[-2:]) for s in times])[ti] % 3 != 0).any()):
        raise ValueError("La plantilla no coincide con la grilla y las horas oficiales.")
    predictor = DownscalingPredictor(modelos, data / "static.npz", device)
    outputs = {key: np.empty((len(sample), 4), dtype=np.float64)
               for key in ("mezcla", "hiroshi", "joaquin")}
    # Conservar el contexto de cada ventana también en los límites de los bloques.
    offsets = [offset for model, _ in predictor.joaquin for offset in getattr(model, "offsets", (-2, -1, 0))]
    past = max(6, -min(offsets))
    future = max(0, max(offsets))
    for start in range(0, len(times), 64):
        stop = min(start + 64, len(times))
        context = max(0, start - past)
        end = min(stop + future, len(times))
        r = predictor.predict(x[context:end], times[context:end], start-context, incluir_componentes=True)
        use = (ti >= start) & (ti < stop)
        for key, field in (("mezcla", "Y"), ("hiroshi", "hiroshi"), ("joaquin", "joaquin")):
            vals = r[field][ti[use]-start, ri[use], ci[use]]
            if not np.isfinite(vals).all():
                raise ValueError(f"Predicción no finita en {key}, bloque {start}.")
            outputs[key][use] = vals
        print(f"Inferencia {stop}/{len(times)} horas", flush=True)
    frame = pd.DataFrame(outputs["mezcla"], columns=VARIABLES)
    frame.insert(0, "id", sample.id)
    if not frame.RH.between(0, 100).all():
        raise ValueError("RH fuera del intervalo físico.")
    csv = out / "submission.csv"
    temp = out / "submission.csv.tmp"
    frame.to_csv(temp, index=False, float_format="%.3f")
    os.replace(temp, csv)
    frame.to_csv(out / "submission.zip", index=False, float_format="%.3f",
                 compression={"method": "zip", "archive_name": "submission.csv"})
    outputs["mezcla"] = pd.read_csv(csv, usecols=VARIABLES).to_numpy()
    outputs["hiroshi"] = outputs["hiroshi"].astype(np.float32).round(3).astype(np.float64).round(3)
    outputs["joaquin"] = outputs["joaquin"].round(3)
    report = {"filas": len(frame), "columnas": VARIABLES, "dispositivo": device, "comparaciones": {}}
    for key, path in (referencias or {}).items():
        ref = pd.read_csv(path, dtype={"id": str})
        if list(ref.columns) != ["id", *VARIABLES] or not ref.id.equals(sample.id):
            raise ValueError(f"Plantilla distinta en la referencia {key}.")
        diff = outputs[key] - ref[VARIABLES].to_numpy()
        if not np.isfinite(diff).all():
            raise ValueError(f"Referencia no finita en {key}.")
        report["comparaciones"][key] = {
            "rmse": np.sqrt(np.mean(diff**2, axis=0)).tolist(),
            "max_abs": np.abs(diff).max(axis=0).tolist(),
            "valores_distintos": (np.abs(diff) > 1e-8).sum(axis=0).tolist()}
    (out / "paridad.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "modelos", "salida"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("mezcla", "hiroshi", "joaquin"):
        parser.add_argument("--ref-" + key, type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    refs = {k: getattr(args, "ref_" + k) for k in ("mezcla", "hiroshi", "joaquin") if getattr(args, "ref_" + k)}
    exportar(args.data, args.modelos, args.salida, args.device, refs)
