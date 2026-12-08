"""Evalúa regresiones térmicas por desnivel y hora contra la mezcla causal."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree
import torch
from torch.nn.functional import grid_sample

from app.downscaling import remap_grid, terrain_gradients
from .especialista_viento import load_block, score
from proposals.gpu_sweep.exp import REPO, make_folds
from train.cnn import read_training


def terrain(static):
    dem = static["dem"].astype(float)
    lat, lon = (np.radians(static[k]) for k in ("wrf_lats", "wrf_lons"))
    north = (lat - lat.mean()) * 6371
    east = (lon - lon.mean()) * 6371 * np.cos(lat.mean())
    xx, yy = np.meshgrid(east, north)
    # La orografía GFS no está en el archivo oficial. Aproximamos su escala
    # con una gaussiana de ancho a media altura de 27 km sobre el DEM WRF.
    sigma = 27 / 2.355 / np.array([np.diff(north).mean(), np.diff(east).mean()])
    dz = ((dem - gaussian_filter(dem, sigma, mode="reflect")) / 1000).ravel()
    slopes = terrain_gradients(dem, static["wrf_lats"], static["wrf_lons"]).reshape(2, -1).T
    aspect = slopes / np.maximum(np.linalg.norm(slopes, axis=1, keepdims=True), 0.01)
    tree = KDTree(np.column_stack((xx.ravel(), yy.ravel())))
    distance = tree.sparse_distance_matrix(tree, 36, output_type="coo_matrix")
    i, j = distance.row, distance.col
    distance.data = np.exp(-0.5 * ((distance.data / 12)**2
                           + ((dem.ravel()[i] - dem.ravel()[j]) / 500)**2
                           + np.square(aspect[i] - aspect[j]).sum(axis=1)))
    return dz, distance.tocsr()


def interpolate(gfs, grid):
    values = torch.as_tensor(gfs[..., 1].copy(), dtype=torch.float32)[:, None]
    return grid_sample(values, grid.expand(len(values), -1, -1, -1),
                       align_corners=True)[:, 0].numpy()


def corrections(times, residual, dz, neighbors):
    """Ajuste por mínimos cuadrados con pesos horarios circulares y espaciales."""
    hours = np.array([int(t[-2:]) for t in times])
    maps = {"desnivel_hora": [], "vecinos_relieve": []}
    fields = residual.reshape(len(hours), -1)
    stats = np.column_stack((np.ones_like(dz), dz, dz**2))
    for hour in range(24):
        difference = (hours - hour + 12) % 24 - 12
        weights = np.exp(-0.5 * (difference / 2)**2)
        mean = np.average(fields, weights=weights, axis=0)
        sufficient = np.column_stack((stats, mean, dz * mean))
        for name, sums in (("desnivel_hora", sufficient.sum(axis=0)),
                           ("vecinos_relieve", (neighbors @ sufficient).T)):
            count, z, z2, r, zr = sums
            # Una escala de 50 m estabiliza pendientes en zonas casi planas.
            slope = (zr / count - z*r/count**2) / (z2/count - (z/count)**2 + 0.05**2)
            maps[name].append((r/count + slope*(dz-z/count)).reshape(residual.shape[1:]))
    return {name: np.stack(values) for name, values in maps.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--predicciones", type=Path, default=Path("runs/mezcla-ventana-h1-h2-v1"))
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    x, y, times, static = read_training(args.data)
    folds = make_folds(x, times)
    config = json.loads((REPO / "models/pesos_conjunto.json").read_text(encoding="utf-8"))
    dz, neighbors = terrain(static)
    grid = torch.tensor(remap_grid(static))
    report = {}
    for name in ("H1", "H2"):
        block = load_block(args.predicciones / name, times, x, y, folds, config)
        fit = folds[name][0]
        residual = y[fit, ..., 1] - interpolate(x[fit], grid)
        maps = corrections(times[fit], residual, dz, neighbors)
        hours = np.array([int(t[-2:]) for t in block.hours])
        gfs = interpolate(block.gfs, grid)
        baseline = block.baseline
        variants = {"mezcla": baseline[..., 1]}
        for model, correction in maps.items():
            thermal = gfs + correction[hours]
            variants[model] = thermal
            variants[model + "_10pct"] = 0.9 * baseline[..., 1] + 0.1 * thermal
        quartiles = np.quantile(dz, [0.25, 0.75])
        # En Perú la noche aproximada de 19 a 07 h corresponde a 00–12 UTC.
        masks = {"relieve_bajo": (dz <= quartiles[0]).reshape(gfs.shape[1:]),
                 "relieve_alto": (dz >= quartiles[1]).reshape(gfs.shape[1:]),
                 "noche": (hours < 12)[:, None, None]}
        metrics = {}
        for variant, temp in variants.items():
            pred = baseline.copy()
            pred[..., 1] = temp
            metrics[variant] = score(pred, block.truth)
            if variant in maps:
                # Diagnóstico retrospectivo del mejor peso convexo para T.
                change = temp - baseline[..., 1]
                cross = np.mean(change * (baseline[..., 1] - block.truth[..., 1]))
                curvature = np.mean(change**2)
                metrics[variant]["peso_optimo_descriptivo"] = float(
                    np.clip(-cross / curvature, 0, 1) if curvature else 0)
            err2 = np.square(pred[..., 1] - block.truth[..., 1])
            metrics[variant]["rmse_T_grupos"] = {
                k: float(np.sqrt(np.mean(err2, where=mask))) for k, mask in masks.items()}
        report[name] = {"ultimo_ajuste": str(max(times[fit])), "ajuste_horas": int(fit.sum()),
                        "inicio": str(min(block.hours)), "fin": str(max(block.hours)), "metricas": metrics}
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
