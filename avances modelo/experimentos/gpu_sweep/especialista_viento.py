"""Evalúa una CNN residual de U/V con predicciones históricas de la mezcla 50/50."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from app.downscaling import remap_grid
from proposals.blend.mezclar import OFFICIAL, combinar_campos
from proposals.gpu_sweep.exp import REPO, make_folds
from proposals.terrain_ridge.model import directional_shelter
from train.cnn import read_training

SEEDS = (0, 17, 42)
EPOCHS = 20
BATCH = 16
RADII = (6000, 15000)


class Block(NamedTuple):
    hours: np.ndarray
    gfs: np.ndarray
    baseline: np.ndarray
    truth: np.ndarray


def load_block(folder, times, x, y, folds, config):
    fit, validation = folds[folder.name]
    hours = np.load(folder / "horas.npy")
    scored = np.logical_or.reduce(list(validation.values())) & (np.array([int(t[-2:]) for t in times]) % 3 == 0)
    if not np.array_equal(hours, times[scored]) or max(times[fit]) >= hours[0]:
        raise ValueError(f"Las horas de {folder.name} no coinciden con el corte cronológico")
    hiroshi = np.load(folder / "hiroshi.npy")
    w = config["pesos"]
    seeds = config["semillas"]
    groups = {}
    for name in ("gcnn192", "cnn192"):
        groups[name] = sum(np.load(folder / f"{name}_{seed}.npy") / len(seeds) for seed in seeds)
    joaquin = (w["gcnn192__ema"] * groups["gcnn192"]
               + w["ridge_th__base"] * np.load(folder / "ridge_th.npy")
               + w["cnn192__ema"] * groups["cnn192"])
    baseline = combinar_campos(hiroshi, joaquin)
    truth = y[scored]
    source = json.loads((folder / "resultados.json").read_text(encoding="utf-8"))
    if source["fin_ajuste"] != max(times[fit]) or baseline.shape != truth.shape:
        raise ValueError(f"Metadatos incompatibles en {folder.name}")
    np.testing.assert_allclose(score(baseline, truth)["score"], source["variantes"]["mezcla_causal"]["score"],
                               rtol=0, atol=5e-8)
    return Block(hours, x[scored], baseline, truth)


def score(prediction, truth):
    rmse = np.sqrt(np.square(prediction - truth).mean(axis=(0, 1, 2)))
    if not np.isfinite(rmse).all():
        raise ValueError("El pronóstico contiene errores no finitos")
    return {"mapas": len(truth), "score": float(1 - (rmse / OFFICIAL).mean()), "rmse": rmse.tolist()}


def inputs(block, grid, dem, barriers, device):
    """Rasgos NCHW y ejes unitarios del viento GFS en coordenadas este/norte."""
    gfs = torch.as_tensor(block.gfs[..., 2:], dtype=torch.float32, device=device).movedim(-1, 1)
    fine = F.grid_sample(gfs, grid.expand(len(gfs), -1, -1, -1), align_corners=True)
    u, v = fine.unbind(1)
    speed = torch.hypot(u, v)
    active = speed >= 1
    safe_speed = speed.clamp_min(1)
    axis = torch.stack((torch.where(active, u / safe_speed, 1.), torch.where(active, v / safe_speed, 0.)), dim=1)
    wind = torch.as_tensor(block.baseline[..., 2:].copy(), dtype=torch.float32, device=device).movedim(-1, 1)
    phase = torch.tensor([int(t[-2:]) for t in block.hours], device=device) * (torch.pi / 12)
    cycle = torch.stack((phase.sin(), phase.cos()), dim=1)[..., None, None].expand(-1, -1, *dem.shape)
    base = torch.cat((fine, wind, speed[:, None], dem.expand(len(gfs), 1, -1, -1), cycle), dim=1)

    # U/V apuntan hacia donde va el viento. Barlovento mira hacia su procedencia.
    sector = (torch.atan2(-v, -u) / (torch.pi / 4)) % 8
    index = sector.floor().long()
    fraction = sector - index
    terrain = []
    for radius_map in barriers:
        for shift in (0, 4):
            low = radius_map.gather(0, (index + shift) % 8)
            high = radius_map.gather(0, (index + shift + 1) % 8)
            terrain.append(torch.where(active, torch.lerp(low, high, fraction), 0.))
    return torch.cat((base, torch.stack(terrain, dim=1)), dim=1), axis


def rotate(correction, axis):
    """Convierte correcciones paralela y perpendicular a U/V."""
    parallel, cross = correction.unbind(1)
    east, north = axis.unbind(1)
    return torch.stack((east * parallel - north * cross, north * parallel + east * cross), dim=1)


def fit_predict(features, axes, residual, fit, test, with_terrain):
    train_x = features[fit]
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    scale = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    train_x, test_x = (train_x - mean) / scale, (features[test] - mean) / scale
    if not with_terrain:
        # Misma capacidad e inicialización en los dos casos. Estos canales no aportan señal.
        train_x[:, -2 * len(RADII):] = 0
        test_x[:, -2 * len(RADII):] = 0
    train_axis, test_axis = axes[fit], axes[test]
    target = residual[fit]
    norms = torch.as_tensor(OFFICIAL[2:], device=train_x.device, dtype=train_x.dtype)[None, :, None, None]
    members = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = nn.Sequential(nn.Conv2d(train_x.shape[1], 16, 3, padding=1), nn.GELU(),
                            nn.Conv2d(16, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 2, 1)).to(train_x.device)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        for _ in range(EPOCHS):
            order = torch.as_tensor(rng.permutation(len(train_x)), device=train_x.device)
            for batch in order.split(BATCH):
                pred = rotate(net(train_x[batch]), train_axis[batch])
                loss = ((pred - target[batch]) / norms).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            parts = [rotate(net(a), b).movedim(1, -1).cpu().numpy()
                     for a, b in zip(test_x.split(BATCH), test_axis.split(BATCH))]
        members.append(np.concatenate(parts))
    return np.mean(members, axis=0)


def compare(block, features, axes, fit, test, subperiods):
    if max(block.hours[fit]) >= min(block.hours[test]):
        raise ValueError("El ajuste del especialista debe preceder a su evaluación")
    reference = block.baseline[test]
    truth = block.truth[test]
    residual = torch.as_tensor(block.truth[..., 2:] - block.baseline[..., 2:],
                               dtype=torch.float32, device=features.device).movedim(-1, 1)
    forecasts = {"mezcla": reference}
    for with_terrain, name in ((False, "cnn"), (True, "cnn_relieve_direccional")):
        prediction = reference.copy()
        prediction[..., 2:] += fit_predict(features, axes, residual, fit, test, with_terrain)
        forecasts[name] = prediction
    results = {}
    for period, rows in subperiods.items():
        metrics = {name: score(pred[rows], truth[rows]) for name, pred in forecasts.items()}
        for stats in metrics.values():
            stats["delta_score"] = stats["score"] - metrics["mezcla"]["score"]
        results[period] = metrics
    return {"mapas_ajuste": int(fit.sum()), "ultimo_ajuste": str(max(block.hours[fit])),
            "primera_evaluacion": str(min(block.hours[test])), "ultima_evaluacion": str(max(block.hours[test])),
            "periodos": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--predicciones", type=Path, default=Path("runs/mezcla-ventana-h1-h2-v1"))
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = read_training(args.data)
    config = json.loads((REPO / "models/pesos_conjunto.json").read_text(encoding="utf-8"))
    folds = make_folds(x, times)
    h1, h2 = (load_block(args.predicciones / name, times, x, y, folds, config) for name in ("H1", "H2"))
    block = Block(*(np.concatenate((a, b)) for a, b in zip(h1, h2)))
    grid = torch.as_tensor(remap_grid(static), device=args.device)
    dem = torch.as_tensor(static["dem"], dtype=torch.float32, device=args.device)
    barriers = [torch.as_tensor(directional_shelter(static, radius), device=args.device) for radius in RADII]
    features, axes = inputs(block, grid, dem, barriers, args.device)
    h1_fit = block.hours < "2024051300"
    h1_all = np.arange(len(block.hours)) < len(h1.hours)
    h1_test = h1_all & ~h1_fit
    all_rows = slice(None)
    report = {"semillas": SEEDS, "epocas": EPOCHS, "radios_m": RADII, "device": args.device,
              "denominadores_RH_T_U_V": OFFICIAL.tolist(), "predicciones_base": str(args.predicciones)}
    report["H1_tardio"] = compare(block, features, axes, h1_fit, h1_test, {"total": all_rows})
    early_h2 = h2.hours < "2024061100"
    report["H2"] = compare(block, features, axes, h1_all, ~h1_all,
                           {"total": all_rows, "dias_2_a_15": early_h2, "dias_16_a_35": ~early_h2})
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
