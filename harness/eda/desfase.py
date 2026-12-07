"""Pruebas rápidas contra el cambio de estación (CPU):

1. Pesos de importancia p(test|x)/p(train|x) con un clasificador sobre el GFS diario (covariate shift).
2. Ridge global con memoria de varios días (medias GFS de 72 h y 7 días previos) frente a t-3..t+3.
3. Ridge ponderado por los pesos de importancia.

    python -m harness.eda.desfase --data data
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from harness.eda.eda import dt, hourly_clim, score
from harness.eda.ventanas_corrida import features

OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])


def importance(x_train, x_test, days_train, days_test, ncomp=20, c=1.0):
    """Pesos por día con regresión logística sobre PCA de medias diarias del GFS."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    def daily(x, days):
        u = np.unique(days)
        return u, np.stack([x[days == d].reshape((days == d).sum(), -1).mean(0) for d in u])
    utr, dtr = daily(x_train, days_train)
    ute, dte = daily(x_test, days_test)
    mu, sd = dtr.mean(0), dtr.std(0) + 1e-6
    pca = PCA(ncomp).fit((dtr - mu) / sd)
    ztr, zte = pca.transform((dtr - mu) / sd), pca.transform((dte - mu) / sd)
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
    clf.fit(np.vstack([ztr, zte]), np.r_[np.zeros(len(ztr)), np.ones(len(zte))])
    p = clf.predict_proba(ztr)[:, 1]
    w = np.clip(p / (1 - p), 0, None)
    w = np.minimum(w, np.quantile(w, 0.98))
    w = w / w.mean()
    return dict(zip(utr, w)), clf.score(np.vstack([ztr, zte]), np.r_[np.zeros(len(ztr)), np.ones(len(zte))])


def ridge_weighted(F_fit, A_fit, F_val, lam, w=None):
    mu, sd = F_fit.mean(0), F_fit.std(0) + 1e-6
    F_fit, F_val = (F_fit - mu) / sd, (F_val - mu) / sd
    if w is not None:
        s = np.sqrt(w)[:, None]
        F_fit, A_fit = F_fit * s, A_fit * s
    K = F_fit @ F_fit.T
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), A_fit)
    return (F_val @ F_fit.T) @ alpha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    tr, te = np.load(a.data / "train.npz"), np.load(a.data / "test.npz")
    X, Y, t = tr["X"].astype(np.float64), tr["Y"].astype(np.float64), tr["times"].astype(str)
    Xt, tt = te["X"].astype(np.float64), te["times"].astype(str)
    dates = dt(t)
    days = np.array([s[:8] for s in t])
    h = np.array([d.hour for d in dates])
    out = {}

    w_day, acc = importance(X, Xt, days, np.array([s[:8] for s in tt]))
    out["clasificador_train_vs_test_acc"] = round(float(acc), 3)
    months = {}
    for d, w in w_day.items():
        months.setdefault(d[4:6], []).append(w)
    out["peso_medio_por_mes"] = {m: round(float(np.mean(v)), 3) for m, v in sorted(months.items())}
    print(json.dumps(out, indent=1), flush=True)

    # Protocolo de validación: ajuste < 16 jun, valida 16-30 jun. Los pesos se recalculan con la
    # validación como "test" para no usar el test real en la selección.
    fit = np.array([d < datetime(2024, 6, 15) for d in dates])
    val = np.array([d >= datetime(2024, 6, 16) for d in dates]) & (h % 3 == 0)
    w_val, acc_v = importance(X[fit], X[val | (np.array([d >= datetime(2024, 6, 16) for d in dates]))],
                              days[fit], days[np.array([d >= datetime(2024, 6, 16) for d in dates])])
    out["acc_validacion"] = round(float(acc_v), 3)
    clim = hourly_clim(Y[fit], h[fit])
    gclim = hourly_clim(X[fit], h[fit])
    Xa = X - gclim[h]
    Xn = Xa / Xa[fit].std((0, 1, 2))
    target = (Y - clim[h]).reshape(len(Y), -1)
    hh = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1)
    base = features(Xn, dates, [("rel", o) for o in range(-3, 4)])
    # Memoria: medias de dominio y de campo de las 72 h y 7 días previos (solo GFS)
    pos = {d: i for i, d in enumerate(dates)}
    def past_mean(hours):
        m = np.zeros((len(dates), Xn.shape[1] * Xn.shape[2] * 4))
        for i, d in enumerate(dates):
            idx = [pos[d - timedelta(hours=k)] for k in range(0, hours, 3) if d - timedelta(hours=k) in pos]
            m[i] = Xn[idx].mean(0).ravel()
        return m
    mem72, mem7d = past_mean(72), past_mean(168)
    fi, vi = np.where(fit)[0], np.where(val)[0]
    ref, Yv = clim[h[val]], Y[val]
    wv = np.array([w_val.get(s, 1.0) for s in days[fi]])
    variants = {
        "t-3..t+3": (np.concatenate([base, hh], 1), None),
        "+ memoria 72h": (np.concatenate([base, mem72, hh], 1), None),
        "+ memoria 72h + 7d": (np.concatenate([base, mem72, mem7d, hh], 1), None),
        "t-3..t+3 ponderado por desfase": (np.concatenate([base, hh], 1), wv),
        "+ memoria 72h ponderado": (np.concatenate([base, mem72, hh], 1), wv),
    }
    for name, (F, w) in variants.items():
        best = None
        for lam in (3e3, 1e4, 3e4):
            pr = ridge_weighted(F[fi], target[fi], F[vi], lam, w)
            s = score(ref + pr.reshape(-1, 70, 35, 4), Yv, ref)
            if best is None or s[0] > best[1][0]:
                best = (lam, s)
        out[name] = {"lambda": best[0], "score": round(best[1][0], 5), "cociente": best[1][1]}
        print(name, out[name], flush=True)
    Path("harness/eda/desfase.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
