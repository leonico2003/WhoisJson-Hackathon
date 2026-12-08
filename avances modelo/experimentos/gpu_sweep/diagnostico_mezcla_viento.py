"""Diagnostica el viento y calibra la mezcla causal con bloques cronológicos de D-007."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter

from app.downscaling import terrain_gradients
from proposals.blend.mezclar import OFFICIAL, VARIABLES
from .especialista_viento import load_block, score
from proposals.gpu_sweep.exp import make_folds
from train.cnn import read_training


def terrain_fields(static):
    dem = static["dem"].astype(np.float64)
    east, north = terrain_gradients(dem, static["wrf_lats"], static["wrf_lons"])
    slope = np.hypot(east, north)
    smooth = uniform_filter(dem, 9)
    roughness = np.sqrt(np.maximum(uniform_filter(dem**2, 9) - smooth**2, 0))
    fields = np.stack((dem, slope, east, north, roughness, dem - smooth), axis=-1)
    return (fields - fields.mean((0, 1))) / fields.std((0, 1)).clip(1e-8), slope


def wind_statistics(p, t):
    error = p - t
    speed = np.linalg.norm(t, axis=-1)
    predicted_speed = np.linalg.norm(p, axis=-1)
    valid = (speed >= 1) & (predicted_speed > 0)
    a, b = p[valid], t[valid]
    angles = np.arctan2(abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), (a * b).sum(-1))
    return {
        "muestras": len(t), "rmse_uv": np.sqrt((error**2).mean(0)).tolist(),
        "sesgo_uv": error.mean(0).tolist(), "desv_error_uv": error.std(0).tolist(),
        "mae_rapidez": float(abs(predicted_speed - speed).mean()),
        "sesgo_rapidez": float((predicted_speed - speed).mean()),
        "muestras_direccion": int(valid.sum()),
        "mae_direccion_grados": float(np.degrees(angles).mean()) if len(a) else None,
    }


def diagnostics(prediction, truth, slope, relative_height, strong):
    p, t = prediction[..., 2:], truth[..., 2:].astype(np.float64)
    speed = np.linalg.norm(t, axis=-1)
    steep = slope >= np.quantile(slope, 0.75)
    border = np.ones(slope.shape, dtype=bool)
    border[1:-1, 1:-1] = False
    masks = {"todos": np.ones_like(speed, dtype=bool), "debil": speed < 1,
             "intermedio": (speed >= 1) & (speed < strong), "fuerte": speed >= strong,
             "pendiente_alta": steep, "otras_pendientes": ~steep,
             "alto_local": relative_height >= np.quantile(relative_height, 0.75),
             "bajo_local": relative_height <= np.quantile(relative_height, 0.25),
             "borde_exterior": border, "interior": ~border}
    report = {}
    for name, mask in masks.items():
        mask = np.broadcast_to(mask, speed.shape)
        if mask.any():
            report[name] = wind_statistics(p[mask], t[mask])
    for axis, name in ((1, "norte"), (2, "este")):
        dp, dt = np.diff(p, axis=axis), np.diff(t, axis=axis)
        report["incremento_" + name] = {
            "rmse_uv": np.sqrt(((dp - dt)**2).mean((0, 1, 2))).tolist(),
            "rms_pronostico_uv": np.sqrt((dp**2).mean((0, 1, 2))).tolist(),
            "rms_observado_uv": np.sqrt((dt**2).mean((0, 1, 2))).tolist(),
        }
    return report


def component_weights(delta, target):
    # Mínimos cuadrados acotados para el peso de Hiroshi en cada componente.
    axes = (0, 1, 2)
    curvature = (delta**2).mean(axes)
    return np.divide((delta * target).mean(axes), curvature,
                     out=np.full(2, 0.5), where=curvature > 0).clip(0, 1)


def terrain_weights(fields, j, delta, truth, initial, auxiliary, device):
    # Un peso por componente y celda. Los seis rasgos topográficos son estáticos.
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    design = tensor(np.concatenate((np.ones_like(fields[..., :1]), fields), axis=-1))
    j, delta, truth, units = map(tensor, (j, delta, truth, OFFICIAL[2:]))
    coef = torch.zeros(design.shape[-1], 2, device=device)
    coef[0] = torch.logit(tensor(initial), eps=1e-4)
    coef.requires_grad_()
    opt = torch.optim.Adam([coef], lr=0.03)
    for _ in range(60):
        p = j + torch.sigmoid(design @ coef) * delta
        error = (p - truth) / units
        loss = error.square().mean()
        if auxiliary:
            grad = sum(error.diff(dim=ax).square().mean() for ax in (1, 2)) / 2
            speed = torch.linalg.vector_norm(p, dim=-1) - torch.linalg.vector_norm(truth, dim=-1)
            loss = loss + 0.25 * (grad + speed.square().mean() / units.square().sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.sigmoid(design @ coef.detach()).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--predicciones", type=Path, default=Path("runs/mezcla-ventana-h1-h2-v1"))
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    x, y, times, static = read_training(args.data)
    fields, slope = terrain_fields(static)
    folds = make_folds(x, times)
    config = json.loads(Path("models/pesos_conjunto.json").read_text())
    blocks, hiroshi = [], []
    for fold in ("H1", "H2"):
        folder = args.predicciones / fold
        blocks.append(load_block(folder, times, x, y, folds, config))
        # Mismo redondeo de Hiroshi que en combinar_campos.
        h = np.load(folder / "hiroshi.npy").astype(np.float32).round(3)
        hiroshi.append(h[..., 2:].astype(np.float64).round(3))
    dates = np.concatenate([b.hours for b in blocks])
    control = np.concatenate([b.baseline for b in blocks])
    truth = np.concatenate([b.truth for b in blocks])
    # La mezcla de viento es lineal y no tiene clipping. Recupera el segundo miembro redondeado.
    h = np.concatenate(hiroshi)
    j = 2 * control[..., 2:] - h
    delta = h - j
    h1 = np.arange(len(dates)) < len(blocks[0].hours)
    early = dates < "2024051300"
    report = {"variables": VARIABLES, "denominadores": OFFICIAL.tolist(), "cortes": {}}
    for name, fit, test in (("H1_tardio", early, h1 & ~early), ("H2", h1, ~h1)):
        if max(dates[fit]) >= min(dates[test]):
            raise ValueError("El ajuste debe terminar antes de la evaluación.")
        t = truth[fit, ..., 2:].astype(np.float64)
        strong = float(np.quantile(np.linalg.norm(t, axis=-1), 0.9))
        weights = component_weights(delta[fit], t - j[fit])
        item = {"mapas_ajuste": int(fit.sum()), "fin_ajuste": max(dates[fit]),
                "inicio": min(dates[test]), "fin": max(dates[test]), "fuerte_desde_ms": strong,
                "peso_hiroshi_uv": weights.tolist(), "variantes": {}, "diagnostico": {}}
        candidates = {"control": control[test, ..., 2:], "pesos_uv": j[test] + weights * delta[test]}
        for auxiliary, label in ((False, "relieve"), (True, "relieve_gradiente_rapidez")):
            w = terrain_weights(fields, j[fit], delta[fit], t, weights, auxiliary, args.device)
            candidates[label] = j[test] + w * delta[test]
        for label, wind in {**candidates, "hiroshi": h[test], "joaquin": j[test]}.items():
            prediction = control[test].copy()
            prediction[..., 2:] = wind
            if label in candidates:
                np.testing.assert_array_equal(prediction[..., :2], control[test, ..., :2])
                item["variantes"][label] = score(prediction, truth[test])
            if label in ("control", "hiroshi", "joaquin"):
                item["diagnostico"][label] = diagnostics(prediction, truth[test], slope, fields[..., -1], strong)
        report["cortes"][name] = item
        print(name, {k: v["score"] for k, v in item["variantes"].items()}, flush=True)
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
