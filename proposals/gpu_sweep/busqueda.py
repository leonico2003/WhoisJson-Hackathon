"""Búsqueda de hiperparámetros con Optuna sobre los cortes B y C (semilla 0, pesos EMA).

    python -m proposals.gpu_sweep.busqueda --pruebas 40 --salida runs/busqueda/gcnn_w7

Se puede cortar y continuar: el estudio queda en estudio.db dentro de la carpeta de salida. El objetivo es la
media del score de B y C con las constantes de Kaggle. El mejor resultado se confirma después con
exp.py en los cuatro cortes y tres semillas antes de usarlo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import torch

from proposals.gpu_sweep.exp import W7, Series, make_folds, predict, prepare_fold, ratios, spec, train
from train.cnn import read_training

REPO = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=REPO / "data")
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--pruebas", type=int, default=40)
    p.add_argument("--arch", default="global_cnn", choices=["global_cnn", "cnn", "residual_unet"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = read_training(a.data)
    data = Series(x, times, torch.device(a.device), y)
    folds = make_folds(x, times)
    prepared = {}
    for name in ("B", "C"):
        fit, subs = folds[name]
        scored_mask = np.zeros(len(times), dtype=bool)
        for mask in subs.values():
            scored_mask |= mask
        scored = np.flatnonzero(scored_mask & (data.hours % 3 == 0))
        prepared[name] = (prepare_fold(data, static, fit, needs_ridge=False), scored, y[scored])

    def objective(trial):
        config = spec("corrected", a.arch,
                      trial.suggest_categorical("width", [128, 192, 256]),
                      trial.suggest_int("epochs", 12, 30), 25,
                      lr=trial.suggest_float("lr", 5e-4, 4e-3, log=True),
                      wd=trial.suggest_float("wd", 1e-5, 5e-2, log=True),
                      offsets=W7,
                      recency=trial.suggest_categorical("recency", [0, 30, 60, 120]))
        config["schedule"] = config["epochs"]
        values = []
        for step, (name, (fold, scored, truth)) in enumerate(prepared.items()):
            _, ema = train(config, data, static, fold, 0)
            err = predict(ema, data, scored, config["offsets"]) - truth
            values.append(1 - ratios(err).mean())
            trial.report(float(np.mean(values)), step)
            del ema
            torch.cuda.empty_cache()
        return float(np.mean(values))

    study = optuna.create_study(direction="maximize", study_name="busqueda",
                                storage=f"sqlite:///{(a.salida / 'estudio.db').as_posix()}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=0))
    if len(study.trials) == 0:
        # Punto de partida: la receta actual con la ventana nueva.
        study.enqueue_trial({"width": 192, "epochs": 18, "lr": 2e-3, "wd": 1e-4, "recency": 0})
    study.optimize(objective, n_trials=a.pruebas)
    best = {"valor": study.best_value, "params": study.best_params}
    (a.salida / "mejor.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
