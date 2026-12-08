"""Prueba pareada de la pérdida auxiliar para la humedad media por mapa."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from proposals.blend.mezclar import combinar_campos
from proposals.gpu_sweep import exp
from .especialista_viento import score
from train.cnn import read_training


def map_mean_loss(model, pred, truth, *, weight):
    rh_error = (pred[..., 0] - truth[..., 0]) / model.y_scale[0]
    return weight * rh_error.mean(dim=(1, 2)).square().mean()


def metrics(pred, truth):
    pred = pred.astype(float)
    result = score(pred, truth)
    mean_error = (pred[..., 0] - truth[..., 0]).mean(axis=(1, 2))
    result["rmse_RH_media_por_mapa"] = float(np.sqrt(np.mean(mean_error**2)))
    return result


def ensemble_pair(folder, candidates, truth):
    bundle = json.loads(Path("models/pesos_conjunto.json").read_text())
    weights, seeds = bundle["pesos"], bundle["semillas"]
    fixed = weights["ridge_th__base"] * np.load(folder / "ridge_th.npy")
    fixed += weights["gcnn192__ema"] * sum(np.load(folder / f"gcnn192_{s}.npy") / len(seeds) for s in seeds)
    hiroshi = np.load(folder / "hiroshi.npy")
    result = {}
    for label, member in candidates.items():
        group = sum((member if s == 0 else np.load(folder / f"cnn192_{s}.npy")) / len(seeds) for s in seeds)
        result[label] = metrics(combinar_campos(hiroshi, fixed + weights["cnn192__ema"] * group), truth)
    archived = json.loads((folder / "resultados.json").read_text())["variantes"]["mezcla_causal"]
    np.testing.assert_allclose(result["control"]["rmse"], archived["rmse"], atol=1e-7, rtol=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x, y, times, static = read_training(Path("data"))
    folds = exp.make_folds(x, times)
    folds["abril"] = (times < "2024032900", {"abril": (times >= "2024033100") & (times < "2024042300")})
    config = exp.CONFIGS["cnn192"]
    report = {"peso_auxiliar": 0.25, "semilla": 0, "configuracion": config, "cortes": {}}
    for name in ("H1", "H2", "abril"):
        fit, blocks = folds[name]
        test = np.logical_or.reduce(list(blocks.values()))
        assert max(times[fit]) < min(times[test])
        series = exp.Series(x[fit], times[fit], "cuda", y[fit])
        evaluation = exp.Series(x[test], times[test], "cuda")
        rows = np.flatnonzero(evaluation.hours % 3 == 0)
        truth = y[test][rows]
        folder = Path("runs/mezcla-ventana-h1-h2-v1") / name
        candidates = {}
        for label, weight in (("control", 0.), ("auxiliar", report["peso_auxiliar"])):
            if name != "abril" and label == "control":
                np.testing.assert_array_equal(evaluation.times[rows], np.load(folder / "horas.npy"))
                candidates[label] = np.load(folder / "cnn192_0.npy")
            else:
                _, ema = exp.train(config, series, static, {"rows": np.arange(fit.sum())}, seed=0,
                                   auxiliary_loss=partial(map_mean_loss, weight=weight) if weight else None)
                candidates[label] = exp.predict(exp.round_to_half(ema), evaluation, rows, config["offsets"])
                np.save(args.salida / f"{name}_{label}.npy", candidates[label])
        result = {"ultimo_ajuste": max(times[fit]), "inicio": min(evaluation.times[rows]),
                  "fin": max(evaluation.times[rows]),
                  "cnn": {k: metrics(v, truth) for k, v in candidates.items()}}
        if name != "abril":
            result["mezcla"] = ensemble_pair(folder, candidates, truth)
        report["cortes"][name] = result
        (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
