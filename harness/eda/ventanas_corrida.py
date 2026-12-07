"""Compara ventanas del GFS que respetan la corrida diaria del WRF (reinicio a las 00 UTC).

    python -m harness.eda.ventanas_corrida --data data

Mismo protocolo que eda.py: ajuste < 16 jun, validación 16-30 jun en horas múltiplo de 3.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from harness.eda.eda import dt, hourly_clim, ridge_dual, score


def features(Xn, dates, spec):
    pos = {d: i for i, d in enumerate(dates)}
    rows = []
    for i, d in enumerate(dates):
        day0 = d.replace(hour=0)
        idx = []
        for kind, o in spec:
            if kind == "rel":           # hora relativa, cruzando días
                q = d + timedelta(hours=o)
            elif kind == "relday":      # hora relativa, recortada al día de la corrida
                q = d + timedelta(hours=o)
                q = min(max(q, day0), day0 + timedelta(hours=23))
            else:                       # hora absoluta del día de la corrida
                q = day0 + timedelta(hours=o)
            idx.append(pos.get(q, i))
        rows.append(idx)
    return Xn[np.array(rows)].reshape(len(dates), -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--salida", type=Path, default=Path("harness/eda/ventanas_corrida.json"))
    a = p.parse_args()
    tr = np.load(a.data / "train.npz")
    X, Y, t = tr["X"].astype(np.float64), tr["Y"].astype(np.float64), tr["times"].astype(str)
    dates = dt(t)
    h = np.array([d.hour for d in dates])
    fit = np.array([d < datetime(2024, 6, 16) for d in dates])
    val = (~fit) & (h % 3 == 0)
    clim = hourly_clim(Y[fit], h[fit])
    gclim = hourly_clim(X[fit], h[fit])
    Xa = X - gclim[h]
    Xn = Xa / Xa[fit].std((0, 1, 2))
    target = (Y - clim[h]).reshape(len(Y), -1)
    hh = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1)
    ref, Yv = clim[h[val]], Y[val]
    fi, vi = np.where(fit)[0], np.where(val)[0]
    rel = lambda r: [("rel", o) for o in r]
    relday = lambda r: [("relday", o) for o in r]
    specs = {
        "t-3..t+3": rel(range(-3, 4)),
        "t-3..t+3 dentro del día": relday(range(-3, 4)),
        "t-3..t+3 día + 00": relday(range(-3, 4)) + [("abs", 0)],
        "t-1..t+1 + día c/3h": rel(range(-1, 2)) + [("abs", k) for k in range(0, 24, 3)],
        "t-3..t+3 día + día c/6h": relday(range(-3, 4)) + [("abs", k) for k in (0, 6, 12, 18)],
        "t-3..t+3 + 00 + 00 siguiente": relday(range(-3, 4)) + [("abs", 0), ("abs", 24)],
    }
    out = {}
    for name, spec in specs.items():
        F = np.concatenate([features(Xn, dates, spec), hh], 1)
        preds = ridge_dual(F[fi], target[fi], F[vi], [3e3, 1e4, 3e4, 1e5])
        best = max(((lam, score(ref + pr.reshape(-1, 70, 35, 4), Yv, ref)) for lam, pr in preds.items()),
                   key=lambda x: x[1][0])
        out[name] = {"lambda": best[0], "score": round(best[1][0], 5), "cociente": best[1][1]}
        print(name, out[name], flush=True)
    a.salida.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
