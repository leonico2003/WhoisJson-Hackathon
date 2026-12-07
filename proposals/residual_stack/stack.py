"""Corrección local del residuo con LightGBM sobre predicciones fuera de muestra (oof.py).

    python -m proposals.residual_stack.stack --oof runs/oof/gcnn192_w7 [--test-salida runs/oof/gcnn192_w7/stack]

Rasgos por celda y hora: predicción base de las 4 variables, su anomalía respecto a la climatología horaria,
GFS interpolado en la celda, medias de dominio del GFS (régimen), relieve y pendientes, fila, columna y hora.
Objetivo: Y − predicción base, un modelo por variable. Validación: ajusta con horas < 16 jun y evalúa
16–30 jun; segunda comprobación con < 16 may → 16 may–15 jun. El factor de encogimiento se elige en la
primera validación. Solo usa horas puntuadas (UTC múltiplo de 3).
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from train.cnn import read_training

OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])
VARS = ["RH", "T", "U", "V"]
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1,
              num_threads=0)


def gfs_at_wrf(static):
    """Índices y pesos bilineales de cada celda WRF en la grilla GFS (fila 0 GFS = norte)."""
    glat, glon = static["gfs_lats"].astype(np.float64), static["gfs_lons"].astype(np.float64)
    wlat, wlon = static["wrf_lats"].astype(np.float64), static["wrf_lons"].astype(np.float64)
    fy = (wlat - glat[0]) / (glat[1] - glat[0])
    fx = (wlon - glon[0]) / (glon[1] - glon[0])
    y0 = np.clip(np.floor(fy).astype(int), 0, len(glat) - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(glon) - 2)
    return y0, fy - y0, x0, fx - x0


def remap(x, idx):
    y0, wy, x0, wx = idx
    a = x[:, y0][:, :, x0]
    b = x[:, y0 + 1][:, :, x0]
    c = x[:, y0][:, :, x0 + 1]
    d = x[:, y0 + 1][:, :, x0 + 1]
    wy, wx = wy[None, :, None, None], wx[None, None, :, None]
    return (1 - wy) * (1 - wx) * a + wy * (1 - wx) * b + (1 - wy) * wx * c + wy * wx * d


def features(pred, x, hours, clim, static, idx):
    n = len(pred)
    dem = static["dem"].astype(np.float32)
    gy, gx = np.gradient(dem)
    rows, cols = np.meshgrid(np.arange(70), np.arange(35), indexing="ij")
    g = remap(x.astype(np.float32), idx)
    dom = x.mean(axis=(1, 2))
    cols_out = {}
    for v, name in enumerate(VARS):
        cols_out[f"pred_{name}"] = pred[..., v]
        cols_out[f"anom_{name}"] = pred[..., v] - clim[hours][..., v]
        cols_out[f"gfs_{name}"] = g[..., v]
        cols_out[f"dom_{name}"] = np.broadcast_to(dom[:, None, None, v], (n, 70, 35))
    for name, arr in (("dem", dem), ("gy", gy), ("gx", gx), ("fila", rows), ("col", cols)):
        cols_out[name] = np.broadcast_to(arr, (n, 70, 35))
    cols_out["hora"] = np.broadcast_to(hours[:, None, None], (n, 70, 35))
    return pd.DataFrame({k: np.ascontiguousarray(v, dtype=np.float32).ravel() for k, v in cols_out.items()})


def score(pred, true):
    r = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2))) / OFFICIAL
    return float(1 - r.mean()), r.round(4).tolist()


def fit_predict(Xf, R, Xp, rounds):
    out = []
    for v in range(4):
        booster = lgb.train(PARAMS, lgb.Dataset(Xf, R[:, v]), num_boost_round=rounds)
        out.append(booster.predict(Xp, num_threads=0))
    return np.stack(out, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--test-salida", type=Path)
    a = p.parse_args()
    x, y, times, static = read_training(a.data)
    oof = np.load(a.oof / "oof.npy")
    hours = np.array([int(t[-2:]) for t in times])
    scored = hours % 3 == 0
    clim = np.stack([y[hours == k].mean(0) for k in range(24)])
    idx = gfs_at_wrf(static)
    s = np.flatnonzero(scored)
    F = features(oof[s], x[s], hours[s], clim, static, idx)
    R = (y[s] - oof[s]).reshape(-1, 4)
    tday = times[s]
    report = {}
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_alpha = None
    for label, cut, end in (("jun16-30", "2024061600", "2024070100"), ("may16-jun15", "2024051600", "2024061600")):
        # Un día de separación entre ajuste y validación.
        fit_mask = np.repeat(tday < str(int(cut[:8]) - 1) + "00", 2450)
        val_rows = (tday >= cut) & (tday < end)
        val_mask = np.repeat(val_rows, 2450)
        corr = fit_predict(F[fit_mask], R[fit_mask], F[val_mask], a.rounds).reshape(-1, 70, 35, 4)
        base = oof[s][val_rows]
        truth = y[s][val_rows]
        res = {str(al): score(base + al * corr, truth) for al in alphas}
        report[label] = res
        if best_alpha is None:
            best_alpha = max(alphas, key=lambda al: res[str(al)][0])
        print(label, json.dumps(res), flush=True)
    report["alpha"] = best_alpha
    (a.oof / "stack_validacion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.test_salida:
        with np.load(a.data / "test.npz") as archive:
            tx, tt = archive["X"], archive["times"].astype(str)
        th = np.array([int(t[-2:]) for t in tt])
        ts = np.flatnonzero(th % 3 == 0)
        test = np.load(a.oof / "test.npy")
        Ft = features(test[ts], tx[ts], th[ts], clim, static, idx)
        corr = fit_predict(F, R, Ft, a.rounds).reshape(-1, 70, 35, 4)
        out = test.copy()
        out[ts] += best_alpha * corr
        out[..., 0] = out[..., 0].clip(0, 100)
        a.test_salida.mkdir(parents=True, exist_ok=True)
        np.save(a.test_salida / "test.npy", out)
        print("test corregido en", a.test_salida, "alpha", best_alpha)


if __name__ == "__main__":
    main()
