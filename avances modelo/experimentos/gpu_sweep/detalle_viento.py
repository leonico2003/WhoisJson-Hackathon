"""Entrena un especialista de detalle local U/V y exporta el intento oficial."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter
from torch import nn
from torch.nn import functional as F

from app.downscaling import remap_grid, terrain_gradients
from app.windowing import window_indices
from proposals.blend.mezclar import OFFICIAL, read
from .especialista_viento import score
from proposals.gpu_sweep.exp import make_folds
from .peso_gfs_viento import calibrate, load_inputs
from train.cnn import read_training, submission_frame

TILE = 9
WEIGHT = 0.10
SEEDS = (0, 17, 42)
EPOCHS = 12
BATCH = 32


def local_detail(field):
    """Anomalía respecto de la media por tesela, incluso en los bordes parciales."""
    mean = F.avg_pool2d(field, TILE, stride=TILE, ceil_mode=True, count_include_pad=False)
    expanded = mean.repeat_interleave(TILE, dim=-2).repeat_interleave(TILE, dim=-1)
    return field - expanded[..., :field.shape[-2], :field.shape[-1]]


def interpolate(x, grid):
    coarse = torch.as_tensor(x, dtype=torch.float32, device=grid.device).movedim(-1, 1)
    return F.grid_sample(coarse, grid.expand(len(x), -1, -1, -1), align_corners=True)


def terrain_features(static, device):
    dem = static["dem"].astype(float)
    smooth = uniform_filter(dem, TILE)
    roughness = np.sqrt(np.maximum(uniform_filter(dem**2, TILE) - smooth**2, 0))
    east, north = terrain_gradients(dem, static["wrf_lats"], static["wrf_lons"])
    fields = np.stack((dem, dem - smooth, roughness, east, north))
    axes = (1, 2)
    standardized = (fields - fields.mean(axis=axes, keepdims=True)) / fields.std(axis=axes, keepdims=True)
    return torch.tensor(standardized, dtype=torch.float32, device=device)


def inputs(maps, times):
    indices, hours = window_indices(times)
    phase = torch.as_tensor(hours, device=maps.device) * (torch.pi / 12)
    cycles = torch.stack((phase.sin(), phase.cos()), dim=1)
    return torch.as_tensor(indices, device=maps.device), cycles


def features(maps, indices, cycles, terrain, rows):
    window = maps[indices[rows]].flatten(1, 2)
    time = cycles[rows, :, None, None].expand(-1, -1, *terrain.shape[1:])
    return torch.cat((window, time, terrain.expand(len(rows), -1, -1, -1)), dim=1)


def fit_predict(x, truth, times, evaluation, eval_times, rows, grid, terrain, checkpoint=None):
    train = interpolate(x, grid)
    mean = train.mean(dim=(0, 2, 3), keepdim=True)
    scale = train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    train = (train - mean) / scale
    validation = (interpolate(evaluation, grid) - mean) / scale
    train_idx, train_cycle = inputs(train, times)
    val_idx, val_cycle = inputs(validation, eval_times)
    target = local_detail(torch.as_tensor(truth[..., 2:].copy(), device=grid.device).movedim(-1, 1))
    units = torch.as_tensor(OFFICIAL[2:], device=grid.device, dtype=target.dtype)[None, :, None, None]
    predictions = []
    states = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(nn.Conv2d(12 + 2 + len(terrain), 32, 3, padding=1), nn.GELU(),
                              nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                              nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                              nn.Conv2d(32, 2, 1)).to(grid.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        for _ in range(EPOCHS):
            order = torch.as_tensor(rng.permutation(len(train)), device=grid.device)
            for batch in order.split(BATCH):
                detail = local_detail(model(features(train, train_idx, train_cycle, terrain, batch)))
                loss = ((detail - target[batch]) / units).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            parts = []
            for batch in torch.as_tensor(rows, device=grid.device).split(BATCH):
                detail = local_detail(model(features(validation, val_idx, val_cycle, terrain, batch)))
                parts.append(detail.cpu())
            predictions.append(torch.cat(parts))
        if checkpoint is not None:
            states[seed] = {key: value.cpu() for key, value in model.state_dict().items()}
        print(f"Semilla {seed} lista con {len(train)} horas de ajuste.", flush=True)
    if checkpoint is not None:
        torch.save({"models": states, "mean": mean.cpu(), "scale": scale.cpu()}, checkpoint)
    return torch.stack(predictions).mean(dim=0)


def add_detail(base, detail):
    output = base.copy()
    wind = torch.from_numpy(base[..., 2:].copy()).movedim(-1, 1)
    correction = local_detail(detail - local_detail(wind))
    output[..., 2:] += WEIGHT * correction.movedim(1, -1).numpy()
    result = torch.from_numpy(output[..., 2:].copy()).movedim(-1, 1)
    np.testing.assert_allclose(F.avg_pool2d(result - wind, TILE, ceil_mode=True),
                               0, rtol=0, atol=1e-10)
    return output


def export(args, x, y, times, grid, terrain, historical):
    base = read(args.base)
    sample = pd.read_csv(Path("data/sample_submission.csv"), dtype={"id": str})
    if not base["id"].equals(sample["id"]):
        raise ValueError("La mezcla base debe seguir los IDs de la plantilla oficial.")
    with np.load(Path("data/test.npz")) as archive:
        test_x, test_times = archive["X"], archive["times"].astype(str)
    _, hours = window_indices(test_times)
    rows = np.flatnonzero(hours % 3 == 0)
    parts = sample["id"].str.split("_", expand=True)
    ti = pd.Index(test_times).get_indexer(parts[0])
    ri = parts[1].to_numpy(dtype=int)
    ci = parts[2].to_numpy(dtype=int)
    maps = np.zeros((len(test_times), 70, 35, 4), dtype=np.float64)
    maps[ti, ri, ci] = base.iloc[:, 1:].to_numpy()
    # Comprueba cobertura, orientación y orden de los mapas antes de ajustarlos.
    pd.testing.assert_frame_equal(submission_frame(sample, maps, test_times), base, check_dtype=False)
    detail = fit_predict(x, y, times, test_x, test_times, rows, grid, terrain,
                         checkpoint=args.salida / "especialista.pt")
    hour, speed, change, residual = historical
    weights = calibrate(hour, speed, change, residual, [])[:, 0]
    gfs = interpolate(test_x[rows], grid).movedim(1, -1).cpu().numpy()[..., 2:]
    maps[rows, ..., 2:] += weights[hours[rows] // 3, None, None, None] * (gfs - maps[rows, ..., 2:])
    maps[rows] = add_detail(maps[rows], detail)
    frame = submission_frame(sample, maps, test_times)
    temp = args.salida / "submission.csv.tmp"
    frame.to_csv(temp, index=False, float_format="%.3f")
    verified = read(temp)
    pd.testing.assert_frame_equal(verified, frame, check_dtype=False)
    pd.testing.assert_frame_equal(verified[["RH", "T"]], base[["RH", "T"]], check_dtype=False)
    if not verified.RH.between(0, 100).all() or np.array_equal(verified[["U", "V"]], base[["U", "V"]]):
        raise ValueError("La salida contiene RH inválida o no aplica el ajuste de viento.")
    temp.replace(args.salida / "submission.csv")
    return {"base": str(args.base), "filas": len(frame), "mapas": len(rows),
            "peso_gfs_por_hora_utc": weights.tolist(),
            "mapas_calibracion_gfs": len(hour), "horas_ajuste_especialista": len(times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = read_training(Path("data"))
    dates, hour, base, wind, truth, _, splits = load_inputs()
    delta = wind - base[..., 2:]
    residual = truth[..., 2:] - base[..., 2:]
    speed = np.linalg.norm(wind, axis=-1)
    folds = make_folds(x, times)
    grid = torch.as_tensor(remap_grid(static), device=args.device)
    terrain = terrain_features(static, args.device)
    report = {"tesela_celdas": TILE, "peso_especialista": WEIGHT, "semillas": SEEDS,
              "epocas": EPOCHS, "cortes": {}}
    for name, fit, test in splits:
        fold = name.split("_")[0]
        train, validation = folds[fold]
        valid = np.logical_or.reduce(list(validation.values()))
        valid_times = times[valid]
        rows = pd.Index(valid_times).get_indexer(dates[test])
        if (rows < 0).any() or max(times[train]) >= min(dates[test]) or max(dates[fit]) >= min(dates[test]):
            raise ValueError(f"Separación cronológica inválida en {name}.")
        detail = fit_predict(x[train], y[train], times[train], x[valid], valid_times, rows, grid, terrain)
        weights = calibrate(hour[fit], speed[fit], delta[fit], residual[fit], [])[:, 0]
        reference = base[test].copy()
        reference[..., 2:] += weights[hour[test] // 3, None, None, None] * delta[test]
        prediction = add_detail(reference, detail)
        metrics = {"mezcla_causal": score(base[test], truth[test]), "gfs_horario": score(reference, truth[test]),
                   "con_detalle": score(prediction, truth[test])}
        report["cortes"][name] = {"metricas": metrics, "ultimo_ajuste_especialista": max(times[train]),
                                  "ultimo_ajuste_gfs": max(dates[fit]), "primer_mapa": min(dates[test])}
        (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, metrics, flush=True)
    report["submission"] = export(args, x, y, times, grid, terrain, (hour, speed, delta, residual))
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["submission"], flush=True)


if __name__ == "__main__":
    main()
