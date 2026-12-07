"""Familia tabular: LightGBM por celda sobre el GFS interpolado a la grilla WRF (sin redes).

    python -m proposals.tabular_family.lgbm --run runs/gpu_sweep/exp-1207-003232 [--test-salida runs/tabular/lgbm]

Rasgos por celda y hora: GFS interpolado en la celda en t-3..t+3 (28), medias de dominio del GFS en t
(régimen, 4), relieve y pendientes, fila, columna y hora del día. Objetivo: Y menos el GFS interpolado en t,
un modelo por variable. Es un sesgo inductivo distinto al de las redes, pensado para sumar diversidad al
conjunto. Para cada corte (A B C S de exp.py) ajusta con las horas de ajuste y guarda el error en las horas
puntuadas en <run>/preds/lgbm_tab__base__<corte>.npy, con su entrada en resultados.json, para que
harness/herramientas/estimar.py lo considere. Con --test-salida además ajusta con todo y predice el test.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from proposals.gpu_sweep.exp import W7, make_folds, offset_indices, ratios
from proposals.residual_stack.stack import gfs_at_wrf, remap
from train.cnn import read_training

PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=300,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1,
              num_threads=0)
RONDAS = 700
CELDAS_POR_HORA = 250


class Rasgos:
    def __init__(self, x, times, static):
        self.idx = gfs_at_wrf(static)
        self.g = remap(x.astype(np.float32), self.idx)            # (n, 70, 35, 4)
        self.win = offset_indices(times, W7)                       # (n, 7)
        self.dom = x.mean(axis=(1, 2)).astype(np.float32)          # (n, 4)
        h = np.array([int(str(t)[-2:]) for t in times])
        self.sin, self.cos = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
        dem = static["dem"].astype(np.float32)
        gy, gx = np.gradient(dem)
        fila, col = np.meshgrid(np.arange(70), np.arange(35), indexing="ij")
        self.fijos = np.stack([dem, gy, gx, fila, col], -1).reshape(-1, 5).astype(np.float32)

    def filas(self, horas, celdas=None):
        """Matriz de rasgos para (hora, celda); celdas=None usa las 2450 celdas de cada hora."""
        if celdas is None:
            hh = np.repeat(horas, 2450)
            cc = np.tile(np.arange(2450), len(horas))
        else:
            hh, cc = horas, celdas
        r, c = cc // 35, cc % 35
        partes = [self.g[self.win[hh, k], r, c] for k in range(self.win.shape[1])]   # 7 x (m, 4)
        partes += [self.dom[hh], self.fijos[cc], self.sin[hh, None], self.cos[hh, None]]
        return np.concatenate(partes, axis=1).astype(np.float32), hh, r, c


def ajustar(R, y, horas_fit, semilla=0):
    rng = np.random.default_rng(semilla)
    hh = np.repeat(horas_fit, CELDAS_POR_HORA)
    cc = rng.integers(0, 2450, size=len(hh))
    X, hh, r, c = R.filas(hh, cc)
    base = R.g[hh, r, c]
    modelos = []
    for v in range(4):
        modelos.append(lgb.train(PARAMS, lgb.Dataset(X, y[hh, r, c, v] - base[:, v]), num_boost_round=RONDAS))
    return modelos


def predecir(R, modelos, horas, lote=48):
    out = np.empty((len(horas), 70, 35, 4), np.float32)
    for s in range(0, len(horas), lote):
        hs = horas[s:s + lote]
        X, hh, r, c = R.filas(hs)
        base = R.g[hh, r, c]
        for v, m in enumerate(modelos):
            out[s:s + lote, ..., v] = (base[:, v] + m.predict(X)).reshape(len(hs), 70, 35)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--cortes", nargs="+", default=["A", "B", "C", "S"])
    p.add_argument("--test-salida", type=Path)
    a = p.parse_args()
    x, y, times, static = read_training(a.data)
    R = Rasgos(x, times, static)
    hours = np.array([int(str(t)[-2:]) for t in times])
    folds = make_folds(x, times)
    res_path, aparte = a.run / "resultados.json", a.run / "lgbm_tab.json"
    entrada = (json.loads(aparte.read_text(encoding="utf-8")) if aparte.exists()
               else {"base": {}, "mejor": "base"})
    for f in a.cortes:
        fit, bloques = folds[f]
        union = np.zeros(len(times), bool)
        for m in bloques.values():
            union |= m
        puntuadas = np.flatnonzero(union & (hours % 3 == 0))
        modelos = ajustar(R, y, np.flatnonzero(fit))
        err = predecir(R, modelos, puntuadas) - y[puntuadas]
        np.save(a.run / "preds" / f"lgbm_tab__base__{f}.npy", err.astype(np.float16))
        q = ratios(err)
        entrada["base"][f] = float(1 - q.mean())
        print(f"corte {f}: {1 - q.mean():.4f} | cocientes {np.round(q, 3)}", flush=True)
        aparte.write_text(json.dumps(entrada, indent=2), encoding="utf-8")
    entrada["base"]["total"] = float(np.mean([entrada["base"][f] for f in ("A", "B", "C", "S") if f in entrada["base"]]))
    aparte.write_text(json.dumps(entrada, indent=2), encoding="utf-8")
    # exp.py reescribe resultados.json entero: se fusiona aca y se puede repetir con --solo-fusionar.
    resultados = json.loads(res_path.read_text(encoding="utf-8"))
    resultados["lgbm_tab"] = entrada
    res_path.write_text(json.dumps(resultados, indent=2), encoding="utf-8")
    print(f"total {entrada['base']['total']:.4f}", flush=True)
    if a.test_salida:
        te = np.load(a.data / "test.npz")
        xt, tt = te["X"], te["times"].astype(str)
        todo_x, todo_t = np.concatenate([x, xt]), np.concatenate([times, tt])
        R2 = Rasgos(todo_x, todo_t, static)
        modelos = ajustar(R2, np.concatenate([y, np.zeros((len(xt),) + y.shape[1:], y.dtype)]), np.arange(len(x)))
        pred = predecir(R2, modelos, np.arange(len(x), len(todo_x)))
        a.test_salida.mkdir(parents=True, exist_ok=True)
        np.save(a.test_salida / "test.npy", pred)
        print("test listo", a.test_salida, flush=True)


if __name__ == "__main__":
    main()
