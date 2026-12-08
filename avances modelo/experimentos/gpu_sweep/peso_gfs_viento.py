"""Calibra pesos compartidos de U/V con predicciones cronológicas de D-007."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import grid_sample

from app.downscaling import remap_grid
from proposals.blend.mezclar import OFFICIAL
from .especialista_viento import load_block, score
from proposals.gpu_sweep.exp import make_folds
from train.cnn import read_training


def calibrate(hours, speed, delta, residual, boundaries):
    # Ajuste cuadrático con el mismo peso para ambas componentes.
    # La penalización hacia el control equivale a la curvatura del grupo.
    group = np.searchsorted(boundaries, speed)
    weights = np.empty((8, len(boundaries) + 1))
    for slot in range(8):
        rows = hours == slot * 3
        prior = 0.25 if slot == 0 else 0.
        change = delta[rows] / OFFICIAL[2:]
        target = residual[rows] / OFFICIAL[2:]
        for level in range(weights.shape[1]):
            selected = group[rows] == level
            d = change[selected]
            curvature = np.sum(d**2)
            weight = prior
            if curvature > 0:
                weight = 0.5 * (prior + np.sum(d * target[selected]) / curvature)
            weights[slot, level] = np.clip(weight, 0, 1)
    return weights


def paired_intervals(dates, squared_errors):
    # Remuestreo pareado por días completos. Conserva los mapas y celdas de cada día.
    days, inverse = np.unique([t[:8] for t in dates], return_inverse=True)
    draws = np.random.default_rng(42).integers(len(days), size=(2000, len(days)))
    counts = np.bincount(inverse)[draws].sum(axis=1)
    scores = {}
    for label, errors in squared_errors.items():
        daily = np.zeros((len(days), 2))
        np.add.at(daily, inverse, errors)
        rmse = np.sqrt(daily[draws].sum(axis=1) / counts[:, None])
        scores[label] = -(rmse / OFFICIAL[2:]).sum(axis=1) / 4
    return {label: np.quantile(scores[label] - scores["fijo"], [0.025, 0.975]).tolist()
            for label in ("hora", "hora_rapidez")}


def load_inputs():
    x, y, times, static = read_training(Path("data"))
    folds = make_folds(x, times)
    config = json.loads(Path("models/pesos_conjunto.json").read_text())
    grid = torch.as_tensor(remap_grid(static))
    hours, bases, winds, truths = [], [], [], []
    for fold in ("H1", "H2"):
        folder = Path("runs/mezcla-ventana-h1-h2-v1") / fold
        block = load_block(folder, times, x, y, folds, config)
        coarse = torch.as_tensor(block.gfs[..., 2:]).movedim(-1, 1)
        wind = grid_sample(coarse, grid.expand(len(coarse), -1, -1, -1), align_corners=True)
        hours.extend(block.hours)
        winds.append(wind.movedim(1, -1).numpy())
        bases.append(block.baseline)
        truths.append(block.truth)
    dates = np.asarray(hours)
    hour = np.array([int(t[-2:]) for t in hours])
    base, wind, truth = map(np.concatenate, (bases, winds, truths))
    early = dates < "2024051300"
    h1 = np.arange(len(dates)) < len(bases[0])
    splits = (("H1_tardio", early, h1 & ~early), ("H2", h1, ~h1))
    return dates, hour, base, wind, truth, static, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    dates, hour, base, wind, truth, _, splits = load_inputs()
    delta = wind - base[..., 2:]
    residual = truth[..., 2:] - base[..., 2:]
    speed = np.linalg.norm(wind, axis=-1)
    report = {}
    for name, fit, test in splits:
        assert max(dates[fit]) < min(dates[test])
        metrics = {"base": score(base[test], truth[test])}
        params = {}
        errors = {}
        for label, boundaries in (("fijo", []), ("hora", []),
                                  ("hora_rapidez", np.quantile(speed[fit], [1/3, 2/3]).tolist())):
            if label == "fijo":
                w = 0.25 * (hour[test, None, None] == 0)
            else:
                table = calibrate(hour[fit], speed[fit], delta[fit], residual[fit], boundaries)
                w = table[hour[test, None, None] // 3, np.searchsorted(boundaries, speed[test])]
                params[label] = {"umbrales_ms": boundaries, "pesos_por_hora_utc": table.tolist()}
            prediction = base[test].copy()
            prediction[..., 2:] += w[..., None] * delta[test]
            metrics[label] = score(prediction, truth[test])
            errors[label] = ((prediction[..., 2:] - truth[test, ..., 2:])**2).mean(axis=(1, 2))
        report[name] = {"ajuste_mapas": int(fit.sum()), "ultimo_ajuste": max(dates[fit]),
                        "inicio": min(dates[test]), "fin": max(dates[test]),
                        "metricas": metrics, "parametros": params,
                        "intervalos_delta_vs_fijo_por_dia": paired_intervals(dates[test], errors)}
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2))
    for name, result in report.items():
        print(name, result["metricas"], result["parametros"])


if __name__ == "__main__":
    main()
