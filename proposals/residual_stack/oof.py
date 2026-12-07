"""Predicciones fuera de muestra de una configuración de gpu_sweep sobre todo el entrenamiento.

    python -m proposals.residual_stack.oof --config gcnn192_w7 --salida runs/oof/gcnn192_w7

Divide los días en bloques contiguos. Cada bloque se predice con redes ajustadas en los demás días, dejando
un día de separación a cada lado. También ajusta las mismas semillas con todo el entrenamiento y predice
las 792 horas del test. Guarda oof.npy (horas de train), test.npy y meta.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from proposals.gpu_sweep.exp import CONFIGS, Series, predict, prepare_fold, train
from train.cnn import read_training

REPO = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=list(CONFIGS))
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--bloques", type=int, default=6)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 17])
    p.add_argument("--kind", choices=["raw", "ema"], default="ema")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(a.device)
    config = CONFIGS[a.config]
    x, y, times, static = read_training(a.data)
    data = Series(x, times, device, y)
    days = np.unique(data.day)
    edges = np.array_split(days, a.bloques)
    oof = np.zeros(y.shape, dtype=np.float32)
    block_id = np.zeros(len(times), dtype=np.int8)
    for b, block_days in enumerate(edges):
        held = np.isin(data.day, block_days)
        guard = np.isin(data.day, np.concatenate([block_days - 1, block_days + 1]))
        fit = ~held & ~guard
        block_id[held] = b
        fold = prepare_fold(data, static, fit, needs_ridge=False)
        rows = np.flatnonzero(held)
        for seed in a.seeds:
            raw, ema = train(config, data, static, fold, seed)
            model = ema if a.kind == "ema" else raw
            oof[rows] += predict(model, data, rows, config["offsets"]) / len(a.seeds)
        print(f"bloque {b}: {held.sum()} horas fuera de muestra, ajuste {fit.sum()}", flush=True)

    with np.load(a.data / "test.npz") as archive:
        tx, tt = archive["X"], archive["times"].astype(str)
    test = Series(tx, tt, device)
    fold = prepare_fold(data, static, np.ones(len(times), dtype=bool), needs_ridge=False)
    test_pred = np.zeros((len(tt), *y.shape[1:]), dtype=np.float32)
    for seed in a.seeds:
        raw, ema = train(config, data, static, fold, seed)
        model = ema if a.kind == "ema" else raw
        test_pred += predict(model, test, np.arange(len(tt)), config["offsets"]) / len(a.seeds)
    np.save(a.salida / "oof.npy", oof)
    np.save(a.salida / "test.npy", test_pred)
    np.save(a.salida / "bloque.npy", block_id)
    (a.salida / "meta.json").write_text(json.dumps(
        {"config": a.config, "seeds": a.seeds, "bloques": a.bloques, "kind": a.kind}, indent=2), encoding="utf-8")
    print("listo", a.salida, flush=True)


if __name__ == "__main__":
    main()
