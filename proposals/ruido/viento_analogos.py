"""Especialista de viento por hora UTC. Sin argumentos compara B/C. --exportar prepara el CSV."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from comparar import ROOT, REPO, PAIRS, SEEDS, exp, split
from app.downscaling import remap_grid
from train.cnn import submission_frame

WIND_WEIGHT = 0.20
OUT = ROOT / "viento_analogos"
HOURS = range(0, 24, 3)


def inputs(x, times):
    if len(x) != len(times) or np.any(times[1:] <= times[:-1]):
        raise ValueError("Serie GFS desordenada")
    pos = {t: i for i, t in enumerate(times)}
    hours = np.array([int(t[-2:]) for t in times])
    # Tendencia GFS de la misma corrida diaria. A las 00 UTC o con huecos vale cero.
    lag = [pos.get(f"{t[:8]}{h-3:02d}", i) if h >= 3 else i
           for i, (t, h) in enumerate(zip(times, hours))]
    return hours, np.concatenate([x, x - x[lag]], axis=-1)


def coarse_wind(x, grid):
    winds = torch.from_numpy(np.ascontiguousarray(x[..., 2:4])).permute(0, 3, 1, 2)
    mapped = torch.nn.functional.grid_sample(winds, grid.expand(len(x), -1, -1, -1),
                                              mode="bilinear", align_corners=True)
    return mapped.permute(0, 2, 3, 1).numpy()


def kernel(fit, query):
    mean = fit.mean(axis=0)
    scale = np.maximum((fit - mean).std(axis=(0, 1, 2)), 1e-5)
    a = ((fit-mean)/scale).reshape(len(fit), -1).astype(np.float64)
    b = ((query-mean)/scale).reshape(len(query), -1).astype(np.float64)
    g = a @ a.T / a.shape[1]
    q = b @ a.T / a.shape[1]
    d = np.maximum(np.diag(g)[:, None] + np.diag(g) - 2*g, 0)
    dq = np.maximum(np.mean(b*b, axis=1)[:, None] + np.diag(g) - 2*q, 0)
    bandwidth = max(float(np.median(d[np.triu_indices(len(a), 1)])), 1e-6)
    return (0.5 * (g + np.exp(-d/bandwidth)), 0.5 * (q + np.exp(-dq/bandwidth)))


def predict_wind(x, y, times, xq, tq, static):
    hours, train_features = inputs(x, times)
    query_hours, query_features = inputs(xq, tq)
    grid = torch.from_numpy(remap_grid(static))
    pred = np.zeros((len(tq), *grid.shape[1:3], 2), dtype=np.float32)
    for h in HOURS:
        tr, te = hours == h, query_hours == h
        if not te.any():
            continue
        if tr.sum() < 3:
            raise ValueError(f"Faltan ejemplos a las {h:02d} UTC")
        gram, cross = kernel(train_features[tr], query_features[te])
        # Las medias, la escala y la regularización se estiman solo con fechas de ajuste.
        colmean = gram.mean(axis=0)
        cross = cross - cross.mean(axis=1, keepdims=True) - colmean + colmean.mean()
        gram = gram - colmean[:, None] - colmean + colmean.mean()
        gram.flat[::len(gram)+1] += 0.20 * max(np.trace(gram)/len(gram), 1e-6)
        resid = (y[tr, ..., 2:] - coarse_wind(x[tr], grid)).reshape(tr.sum(), -1)
        bias = resid.mean(axis=0)
        coef = np.linalg.solve(gram, resid-bias)
        pred[te] = coarse_wind(xq[te], grid) + (bias + cross @ coef).reshape(pred[te].shape)
    if not np.isfinite(pred).all():
        raise ValueError("Predicción de viento no finita")
    return pred


def reference(fold, times, y, idx, all_scored):
    hist = REPO / "runs/gpu_sweep/exp-1206-095628/preds"
    nets = ROOT / f"redes_{fold}"
    if not np.array_equal(np.load(nets / "times.npy"), times[idx]):
        raise ValueError("Las fechas de los modelos de Joaquín no coinciden")
    rows = np.searchsorted(all_scored, idx)
    components = [np.load(hist / f"{name}__{fold}.npy", mmap_mode="r")[rows,...,2:].astype(np.float32)
                  for name in ["ridge_th__base", "gcnn192__raw"]]
    for _, name, kind in PAIRS:
        components.append(np.mean([np.load(nets / f"{name}_{kind}_{s}.npy", mmap_mode="r")[...,2:]
                                   for s in SEEDS], axis=0))
    hdir = ROOT / f"hiroshi_{fold}"
    ht = np.load(hdir / "times.npy").astype(str)
    hi = pd.Index(ht).get_indexer(times[idx])
    if np.any(hi < 0):
        raise ValueError("Faltan horas de Hiroshi")
    eh = np.load(hdir / "pred.npy", mmap_mode="r")[hi,...,2:] - y[idx,...,2:]
    return (eh + np.mean(components, axis=0)) * 0.5


def rmse(err):
    return np.sqrt(np.mean(err.astype(float)**2, axis=(0,1,2)))


def evaluate(x, y, times, static):
    results = {}
    for fold in ["B", "C"]:
        cutoff, idx, all_scored = split(times, fold)
        fit = times < cutoff
        query = (times >= cutoff) & (times <= times[idx[-1]])
        estimate = predict_wind(x[fit], y[fit], times[fit], x[query], times[query], static)
        pos = np.searchsorted(times[query], times[idx])
        new_error = estimate[pos] - y[idx,...,2:]
        control = reference(fold,times,y,idx,all_scored)
        metrics = json.loads((ROOT / f"resultado_{fold}.json").read_text(encoding="utf-8"))["por_modelo"]["mezcla_con_ruido"]
        base = rmse(control)
        expected = [metrics["RMSE_por_variable"][v] for v in ("U","V")]
        np.testing.assert_allclose(base, expected, rtol=1e-5)
        mixed = (1-WIND_WEIGHT)*control + WIND_WEIGHT*new_error
        candidate = rmse(mixed)
        delta = float(np.sum((base-candidate)/exp.OFFICIAL[2:])/4)
        days = np.array([t[:8] for t in times[idx]])
        daily = {str(d):float(np.sum((rmse(control[days==d])-rmse(mixed[days==d]))/exp.OFFICIAL[2:])/4)
                 for d in np.unique(days)}
        results[fold] = dict(control=metrics["score"], candidato=metrics["score"]+delta, delta=delta,
                             rmse_base_uv=base.tolist(), rmse_candidato_uv=candidate.tolist(), delta_por_dia=daily)
        print(f"{fold} | control {metrics['score']:.6f} | candidato {metrics['score']+delta:.6f} | delta {delta:+.6f}",flush=True)
    OUT.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=OUT, suffix=".tmp", mode="w", encoding="utf8", delete=False) as f:
        json.dump(results, f, indent=2)
    Path(f.name).replace(OUT / "validacion.json")


def export(x, y, times, static):
    with np.load(REPO / "data/test.npz") as z:
        tq = z["times"].astype(str)
        wind = predict_wind(x, y, times, z["X"], tq, static)
    sample = pd.read_csv(REPO / "data/sample_submission.csv",dtype={"id":str})
    base = pd.read_csv(ROOT/"envio_ruido/submission.csv",dtype={"id":str})
    if not base["id"].equals(sample["id"]) or not base.columns.equals(sample.columns):
        raise ValueError("El CSV de referencia difiere de la plantilla")
    full = np.zeros((*wind.shape[:-1],4),dtype=np.float32)
    full[...,2:] = wind
    mapped = submission_frame(sample, full, tq)
    base[["U","V"]] = (1-WIND_WEIGHT)*base[["U","V"]] + WIND_WEIGHT*mapped[["U","V"]]
    if not np.isfinite(base[["RH","T","U","V"]].to_numpy()).all():
        raise ValueError("El envío contiene valores no finitos")
    OUT.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=OUT, suffix=".tmp", mode="w", newline="", encoding="utf8", delete=False) as f:
        base.to_csv(f,index=False,float_format="%.3f")
    Path(f.name).replace(OUT / "submission.csv")
    print(OUT / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exportar",action="store_true",help="Ajusta con todo train y prepara el CSV")
    args = parser.parse_args()
    (export if args.exportar else evaluate)(*exp.read_training(REPO / "data"))

