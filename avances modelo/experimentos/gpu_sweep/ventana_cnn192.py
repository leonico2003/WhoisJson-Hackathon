"""Compara dos ventanas de la CNN-192 con la receta EMA de la entrega y semilla 0."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from proposals.gpu_sweep.exp import CONFIGS, OFFICIAL, Series, make_folds, predict, train
from train.cnn import read_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = read_training(args.data)
    folds = make_folds(x, times)
    control = CONFIGS["cnn192"]
    # La CNN toma el último mapa como base física de la hora objetivo.
    windows = {"causal": control["offsets"], "centrada": (-3, -2, -1, 1, 2, 3, 0)}
    report = {"config": control, "ventanas": windows, "semilla": 0, "pesos": "ema",
              "torch": str(torch.__version__), "device": args.device,
              "denominadores": OFFICIAL.tolist(), "cortes": {}}
    for name in ("H1", "H2"):
        fit, blocks = folds[name]
        validate = np.logical_or.reduce(list(blocks.values()))
        # Construir ventanas por separado evita cruzar la frontera de ajuste.
        training = Series(x[fit], times[fit], args.device, y[fit])
        evaluation = Series(x[validate], times[validate], args.device)
        rows = np.flatnonzero(evaluation.hours % 3 == 0)
        truth = y[validate][rows]
        fold = {"rows": np.arange(len(training.times))}
        metrics = {"horas_ajuste": len(training.times), "mapas": len(rows),
                   "fin_ajuste": training.times[-1],
                   "primer_mapa": evaluation.times[rows[0]], "ultimo_mapa": evaluation.times[rows[-1]]}
        report["cortes"][name] = metrics
        for label, offsets in windows.items():
            print(f"{name} {label}: {len(training.times)} horas de ajuste, {len(rows)} mapas", flush=True)
            config = {**control, "offsets": offsets}
            raw, ema = train(config, training, static, fold, seed=0)
            prediction = predict(ema, evaluation, rows, offsets)
            rmse = np.sqrt(np.square(prediction.astype(np.float64) - truth).mean(axis=(0, 1, 2)))
            if not np.isfinite(rmse).all():
                raise ValueError(f"RMSE inválido en {name} {label}")
            metrics[label] = {"score": float(1 - (rmse / OFFICIAL).mean()), "rmse": rmse.tolist()}
            np.savez(args.salida / f"{name}_{label}.npz", times=evaluation.times[rows], pred=prediction)
            (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{name} {label}: {metrics[label]}", flush=True)
            del raw, ema


if __name__ == "__main__":
    main()
