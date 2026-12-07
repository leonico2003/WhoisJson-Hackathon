"""Diagnóstico del viento en las horas puntuadas de una corrida de validación."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows, terrain_gradients
from app.windowing import window_indices
from train.cnn import locate_data, read_training


def diagnose(directory, data):
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    x, y, times, static = read_training(data)
    mask = np.isin(times, result["evaluation_times"])
    if not mask.any() or not np.array_equal(times[mask], result["evaluation_times"]):
        raise ValueError("El bloque de evaluación guardado debe corresponder al archivo de ajuste.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(directory / "model.pt", device)
    indices, hours = window_indices(times[mask], model.window_size)
    scored = hours % 3 == 0
    pred = predict_windows(model, x[mask][indices[scored]], times[mask][scored])[..., 2:]
    observed = y[mask][scored, ..., 2:]
    gradient = terrain_gradients(static["dem"], static["wrf_lats"], static["wrf_lons"])
    slope = np.linalg.norm(gradient, axis=0)
    steep = slope >= np.quantile(slope, 0.75)
    report = {}
    for key, cells in (("all", np.ones_like(steep)), ("steepest_quartile", steep),
                       ("other_cells", ~steep)):
        p = pred[:, cells].astype(np.float64)
        t = observed[:, cells].astype(np.float64)
        speed = np.linalg.norm(t, axis=-1)
        forecast_speed = np.linalg.norm(p, axis=-1)
        valid = (speed >= 1) & (forecast_speed > 0)
        dot = (p * t).sum(-1)
        cross = p[..., 0] * t[..., 1] - p[..., 1] * t[..., 0]
        angles = np.degrees(np.arctan2(abs(cross[valid]), dot[valid]))
        rmse = np.sqrt(((p - t) ** 2).mean(axis=(0, 1)))
        report[key] = {
            "cells": int(cells.sum()), "hours": int(scored.sum()),
            "u_rmse_ms": float(rmse[0]), "v_rmse_ms": float(rmse[1]),
            "speed_mae_ms": float(np.abs(speed - forecast_speed).mean()),
            "direction_count": int(valid.sum()),
            "direction_mae_deg": float(angles.mean()) if angles.size else None,
        }
    (directory / "wind.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    data = locate_data()
    for directory in args.directories:
        print(directory, diagnose(directory, data)["all"])
