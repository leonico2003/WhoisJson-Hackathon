"""Pesos de mezcla por variable entre la familia de Hiroshi y el conjunto de Joaquín, validados fuera del
período donde se eligen.

    python -m harness.herramientas.mezcla_familias

Usa runs/hiroshi_corte/{B,C}/pred.npy (Hiroshi ajustado antes de cada corte) y los errores guardados del
conjunto en runs/gpu_sweep/exp-1207-003232/preds. Elige pesos en el corte B (1–15 jun) y los evalúa en el
corte C (16–30 jun), y al revés con B (16–30 jun) como segunda lectura. Imprime 0,5 fijo frente a por variable.
"""
import json
from pathlib import Path

import numpy as np

from proposals.gpu_sweep.exp import make_folds
from train.cnn import read_training

O = np.array([25.360, 2.0652, 2.6776, 2.0876])
RUN = Path("runs/gpu_sweep/exp-1207-003232/preds")
CONJUNTO = {"gcnn192_w7__ema": .25, "ridge_th__base": .25, "cnn192_w7__raw": .25, "gcnn192__raw": .25}
GRILLA = np.round(np.arange(0, 1.0001, 0.05), 2)


def cocientes(e):
    return np.sqrt((e.astype(np.float64) ** 2).mean(axis=(0, 1, 2))) / O


def errores(corte, x, y, times, hours, folds):
    fit, bloques = folds[corte]
    union = np.zeros(len(times), bool)
    for m in bloques.values():
        union |= m
    idx = np.flatnonzero(union & (hours % 3 == 0))
    ej = sum(w * np.load(RUN / f"{k}__{corte}.npy").astype(np.float32) for k, w in CONJUNTO.items())
    ph = np.load(f"runs/hiroshi_corte/{corte}/pred.npy")
    th = np.load(f"runs/hiroshi_corte/{corte}/times.npy").astype(str)
    pos = {t: i for i, t in enumerate(th)}
    eh = ph[[pos[t] for t in times[idx]]] - y[idx]
    return times[idx], ej, eh.astype(np.float32)


def mejores_pesos(ej, eh):
    w = np.zeros(4)
    for v in range(4):
        w[v] = GRILLA[np.argmin([np.sqrt((((1 - g) * ej[..., v] + g * eh[..., v]) ** 2).mean()) for g in GRILLA])]
    return w


def main():
    x, y, times, _ = read_training(Path("data"))
    hours = np.array([int(str(t)[-2:]) for t in times])
    folds = make_folds(x, times)
    tb, ejb, ehb = errores("B", x, y, times, hours, folds)
    tc, ejc, ehc = errores("C", x, y, times, hours, folds)
    q1 = tb < "2024061600"
    salida = {}
    for nombre, (ajuste, prueba) in {"elegir B 1-15 jun, probar C 16-30 jun": ((ejb[q1], ehb[q1]), (ejc, ehc)),
                                     "elegir C 16-30 jun, probar B 1-15 jun": ((ejc, ehc), (ejb[q1], ehb[q1]))}.items():
        w = mejores_pesos(*ajuste)
        ej, eh = prueba
        r = {"solo Joaquin": cocientes(ej), "solo Hiroshi": cocientes(eh), "0,5 fijo": cocientes(0.5 * ej + 0.5 * eh),
             "por variable": cocientes((1 - w) * ej + w * eh)}
        print(f"\n{nombre} | pesos Hiroshi por variable {w}")
        for k, q in r.items():
            print(f"  {k:14s} {1 - q.mean():.4f}  {np.round(q, 4)}")
        salida[nombre] = {"pesos_hiroshi": w.tolist(), **{k: float(1 - q.mean()) for k, q in r.items()}}
    Path("runs/hiroshi_corte/mezcla.json").write_text(json.dumps(salida, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
