"""Entrena alumnos con train + horas de test pseudo-etiquetadas y predice el test.

    python -m proposals.self_training.final --maestro runs/familias/familias.npz --campo mezcla \
        --configs gcnn192_w7 cnn192_w7 --semillas 0 17 42 7 --salida runs/alumno/v1

El maestro es un archivo .npz con `times` (horas de test) y un campo (n, 70, 35, 4), p. ej. la mezcla 50/50
vigente en las 264 horas puntuadas. Cada configuración se ajusta con todas las horas de train (Y real) más
las horas del maestro (Y pseudo). Guarda test.npy (792 horas), un .npy por configuración y los pesos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from proposals.global_ridge.model import checkpoint, round_to_half
from proposals.gpu_sweep.exp import CONFIGS, Series, predict, prepare_fold, train
from train.cnn import read_training

REPO = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maestro", type=Path, required=True)
    p.add_argument("--campo", default="mezcla")
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--kind", default="ema", choices=["ema", "raw"])
    p.add_argument("--semillas", nargs="+", type=int, default=[0, 17, 42, 7])
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(a.device)
    x, y, times, static = read_training(a.data)
    with np.load(a.data / "test.npz") as archive:
        tx, tt = archive["X"], archive["times"].astype(str)
    with np.load(a.maestro) as archive:
        mt, pseudo = archive["times"].astype(str), archive[a.campo].astype(np.float32)
    pos = {t: i for i, t in enumerate(tt)}
    ty = np.zeros((len(tt), *y.shape[1:]), dtype=np.float32)
    labeled = np.zeros(len(tt), dtype=bool)
    for t, field in zip(mt, pseudo):
        ty[pos[t]] = field
        labeled[pos[t]] = True
    cx = np.concatenate([x, tx])
    cy = np.concatenate([y, ty])
    ct = np.concatenate([times, tt])
    data = Series(cx, ct, device, cy)
    fit = np.concatenate([np.ones(len(times), dtype=bool), labeled])
    test_rows = np.arange(len(times), len(ct))
    fold = prepare_fold(data, static, fit, needs_ridge=False)
    total = np.zeros((len(tt), *y.shape[1:]), dtype=np.float64)
    report = {"maestro": str(a.maestro), "campo": a.campo, "horas_pseudo": int(labeled.sum()), "configs": {}}
    for name in a.configs:
        config = CONFIGS[name]
        acc = np.zeros_like(total)
        for seed in a.semillas:
            raw, ema = train(config, data, static, fold, seed)
            model = ema if a.kind == "ema" else raw
            round_to_half(model)
            acc += predict(model, data, test_rows, config["offsets"]) / len(a.semillas)
            torch.save(checkpoint(model, config["offsets"], half=True), a.salida / f"{name}_{a.kind}_semilla{seed}.pt")
            print(f"{name} semilla {seed} listo", flush=True)
            del raw, ema, model
            torch.cuda.empty_cache()
        np.save(a.salida / f"{name}.npy", acc.astype(np.float32))
        total += acc / len(a.configs)
        report["configs"][name] = a.semillas
    np.save(a.salida / "test.npy", total.astype(np.float32))
    (a.salida / "alumno.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("listo", a.salida, flush=True)


if __name__ == "__main__":
    main()
