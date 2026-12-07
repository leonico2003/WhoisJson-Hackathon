"""Valida el auto-entrenamiento con pseudo-etiquetas simulando el test en cortes temporales.

    python -m proposals.self_training.validar --config gcnn192_w7 --folds C B

Para cada corte: un maestro (promedio de semillas) se ajusta con las horas de ajuste y predice todas las
horas del bloque validado, sin ver su Y. Un alumno se ajusta con las horas de ajuste (Y real) más las del
bloque validado (Y del maestro). Se comparan maestro, alumno y su promedio contra el Y real, en las horas
puntuadas. El test oficial no se usa.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from proposals.gpu_sweep.exp import CONFIGS, Series, make_folds, predict, prepare_fold, ratios, train
from train.cnn import read_training

REPO = Path(__file__).resolve().parents[2]


def run_seeds(config, data, static, fit_mask, rows, seeds):
    fold = prepare_fold(data, static, fit_mask, needs_ridge=False)
    out = 0
    for seed in seeds:
        _, ema = train(config, data, static, fold, seed)
        out = out + predict(ema, data, rows, config["offsets"]) / len(seeds)
        del ema
        torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="gcnn192_w7", choices=list(CONFIGS))
    p.add_argument("--folds", nargs="+", default=["C", "B"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 17, 42])
    p.add_argument("--peso-pseudo", type=float, default=1.0,
                   help="fraccion de horas pseudo-etiquetadas que entran al alumno (1 = todas)")
    p.add_argument("--solo-puntuadas", action="store_true",
                   help="el alumno solo ve pseudo-etiquetas en horas UTC multiplo de 3, como en el test")
    p.add_argument("--rondas", type=int, default=1, help="rondas de auto-entrenamiento (el alumno pasa a maestro)")
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--salida", type=Path, default=REPO / "runs" / "self_training")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(a.device)
    config = CONFIGS[a.config]
    x, y, times, static = read_training(a.data)
    data = Series(x, times, device, y)
    folds = make_folds(x, times)
    hours = data.hours
    report = {}
    for name in a.folds:
        fit, subs = folds[name]
        block = np.zeros(len(times), dtype=bool)
        for mask in subs.values():
            block |= mask
        all_rows = np.flatnonzero(block)
        scored = np.flatnonzero(block & (hours % 3 == 0))
        teacher_all = run_seeds(config, data, static, fit, all_rows, a.seeds)
        pos = {r: i for i, r in enumerate(all_rows)}
        teacher = teacher_all[[pos[r] for r in scored]]
        y_mod = y.copy()
        y_mod[all_rows] = teacher_all
        pseudo = block.copy()
        if a.solo_puntuadas:
            pseudo &= hours % 3 == 0
        if a.peso_pseudo < 1:
            rng = np.random.default_rng(0)
            pseudo &= rng.random(len(times)) < a.peso_pseudo
        student_data = Series(x, times, device, y_mod)
        student = run_seeds(config, student_data, static, fit | pseudo, scored, [s + 1000 for s in a.seeds])
        extra = []
        for ronda in range(2, a.rondas + 1):
            # El alumno de la ronda anterior etiqueta de nuevo el bloque y entrena un alumno nuevo.
            relabel = run_seeds(config, student_data, static, fit | pseudo, all_rows,
                                [s + 1000 * (ronda - 1) for s in a.seeds])
            y_mod[all_rows] = relabel
            del student_data
            torch.cuda.empty_cache()
            student_data = Series(x, times, device, y_mod)
            nuevo = run_seeds(config, student_data, static, fit | pseudo, scored, [s + 1000 * ronda for s in a.seeds])
            extra.append((f"alumno_r{ronda}", nuevo))
        truth = y[scored]
        res = {}
        for label, pred in (("maestro", teacher), ("alumno", student), ("promedio", (teacher + student) / 2), *extra):
            r = ratios(pred - truth)
            res[label] = {"score": round(float(1 - r.mean()), 5), "RH,T,U,V": r.round(4).tolist()}
        report[name] = res
        print(name, json.dumps(res), flush=True)
        del student_data
        torch.cuda.empty_cache()
    (a.salida / f"{a.config}_{'-'.join(a.folds)}{'_puntuadas' if a.solo_puntuadas else ''}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
