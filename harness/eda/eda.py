"""EDA orientado a modelado. Desde la raíz del repo:

    python -m harness.eda.eda --data data --salida harness/eda

Escribe resultados.json y figuras en la carpeta de salida. Ajuste: horas < 16 jun; validación: 16-30 jun,
solo horas UTC múltiplo de 3 (como Kaggle). Nada usa Y de validación para ajustar, salvo la elección del
lambda del ridge, que se reporta como techo optimista.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

VARS = ["RH", "T", "U", "V"]


def load(data):
    tr = np.load(data / "train.npz")
    te = np.load(data / "test.npz")
    st = np.load(data / "static.npz")
    return (tr["X"].astype(np.float64), tr["Y"].astype(np.float64), tr["times"].astype(str),
            te["X"].astype(np.float64), te["times"].astype(str), st)


def dt(t):
    return np.array([datetime.strptime(s, "%Y%m%d%H") for s in t])


def hourly_clim(Y, h):
    return np.stack([Y[h == k].mean(0) for k in range(24)])


def score(pred, true, ref):
    r = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    d = np.sqrt(((ref - true) ** 2).mean(axis=(0, 1, 2)))
    return float(1 - (r / d).mean()), (r / d).round(4).tolist(), r.round(4).tolist()


def interp_check(X, dates):
    """¿El GFS horario es interpolación lineal de nodos cada 3 h? Error relativo del interpolado lineal."""
    pos = {d: i for i, d in enumerate(dates)}
    out = {}
    for name, arr in (("X", X),):
        errs, sds = [], []
        for i, d in enumerate(dates):
            if d.hour % 3 == 0:
                continue
            a = d - timedelta(hours=d.hour % 3)
            b = a + timedelta(hours=3)
            if a in pos and b in pos:
                w = (d.hour % 3) / 3
                lin = (1 - w) * arr[pos[a]] + w * arr[pos[b]]
                errs.append(((arr[i] - lin) ** 2).mean(axis=(0, 1)))
                sds.append(((arr[i] - arr[pos[a]]) ** 2).mean(axis=(0, 1)))
        out[name] = (np.sqrt(np.mean(errs, 0)) / np.sqrt(np.mean(sds, 0))).round(4).tolist()
    return out


def lagged(Xn, dates, offsets):
    pos = {d: i for i, d in enumerate(dates)}
    idx = np.array([[pos.get(d + timedelta(hours=o), i) for o in offsets] for i, d in enumerate(dates)])
    return Xn[idx].reshape(len(dates), -1)


def ridge_dual(F_fit, A_fit, F_val, lams):
    mu, sd = F_fit.mean(0), F_fit.std(0) + 1e-6
    F_fit, F_val = (F_fit - mu) / sd, (F_val - mu) / sd
    K = F_fit @ F_fit.T
    Kv = F_val @ F_fit.T
    ev, U = np.linalg.eigh(K)
    UA = U.T @ A_fit
    KvU = Kv @ U
    return {lam: KvU @ (UA / (ev + lam)[:, None]) for lam in lams}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--salida", type=Path, default=Path("harness/eda"))
    a = p.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    X, Y, t, Xt, tt, st = load(a.data)
    dates, dates_t = dt(t), dt(tt)
    h = np.array([d.hour for d in dates])
    R = {}

    # 1. Resolución temporal real
    R["gfs_interp_lineal_err_rel"] = dict(zip(VARS, interp_check(X, dates)["X"]))
    pos = {d: i for i, d in enumerate(dates)}
    e1 = [((Y[pos[d]] - Y[pos[d - timedelta(hours=1)]]) ** 2).mean((0, 1)) for d in dates
          if d - timedelta(hours=1) in pos]
    R["wrf_rms_cambio_1h"] = dict(zip(VARS, np.sqrt(np.mean(e1, 0)).round(3).tolist()))

    # 2. Salto de estación: medias mensuales de GFS (dominio) y de WRF
    months = np.array([d.month for d in dates])
    mt = np.array([d.month for d in dates_t])
    R["gfs_media_mensual"] = {int(m): X[months == m].mean((0, 1, 2)).round(3).tolist() for m in np.unique(months)}
    R["gfs_media_mensual"].update({f"test_{int(m)}": Xt[mt == m].mean((0, 1, 2)).round(3).tolist()
                                    for m in np.unique(mt)})
    R["gfs_sd_mensual"] = {int(m): X[months == m].std((0, 1, 2)).round(3).tolist() for m in np.unique(months)}
    R["gfs_sd_mensual"].update({f"test_{int(m)}": Xt[mt == m].std((0, 1, 2)).round(3).tolist()
                                 for m in np.unique(mt)})
    R["wrf_media_mensual"] = {int(m): Y[months == m].mean((0, 1, 2)).round(3).tolist() for m in np.unique(months)}

    # Distancia de test a train en el espacio PCA del GFS (fracción fuera del rango 1-99 % de train)
    Xf = X.reshape(len(X), -1)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Z = (Xf - mu) / sd
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt[:10].T
    Pt = ((Xt.reshape(len(Xt), -1) - mu) / sd) @ Vt[:10].T
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    R["test_fuera_rango_pc1_10"] = ((Pt < lo) | (Pt > hi)).mean(0).round(3).tolist()
    Pj = P[months == 6]
    R["junio_fuera_rango_pc1_10_ref"] = ((Pj < lo) | (Pj > hi)).mean(0).round(3).tolist()
    R["gfs_var_explicada_pc1_10"] = (S[:10] ** 2 / (S ** 2).sum()).round(4).tolist()

    # 3. Descomposición de varianza de Y (ajuste) y rango efectivo de las anomalías
    fit = np.array([d < datetime(2024, 6, 16) for d in dates])
    val = (~fit) & (h % 3 == 0)
    clim = hourly_clim(Y[fit], h[fit])
    tot = Y[fit].var(0).mean((0, 1)) + 0  # varianza temporal media por píxel
    anom = Y[fit] - clim[h[fit]]
    R["var_temporal_explicada_por_clim_horaria"] = dict(zip(VARS, (1 - anom.var(0).mean((0, 1)) / tot).round(4).tolist()))
    R["var_espacial_vs_temporal"] = dict(zip(VARS, (Y[fit].mean(0).var((0, 1)) / tot).round(3).tolist()))
    eofs = {}
    for v, name in enumerate(VARS):
        A = anom[..., v].reshape(fit.sum(), -1)
        A = A - A.mean(0)
        s = np.linalg.svd(A, compute_uv=False)
        c = np.cumsum(s ** 2) / (s ** 2).sum()
        eofs[name] = {k: round(float(c[k - 1]), 4) for k in (1, 3, 5, 10, 20, 50, 100)}
    R["eof_var_acumulada_anomalias"] = eofs

    # 4. Baselines y techo lineal en validación 16-30 jun
    ref = clim[h[val]]
    Yv = Y[val]
    R["val_clim"] = score(ref, Yv, ref)
    gclim = hourly_clim(X[fit], h[fit])
    Xa = X - gclim[h]
    Xn = Xa / Xa[fit].std((0, 1, 2))
    target = (Y - clim[h]).reshape(len(Y), -1)
    hh = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1)
    fit_idx = np.where(fit)[0]
    val_idx = np.where(val)[0]
    lams = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
    windows = {
        "t": [0], "t-2..t": [-2, -1, 0], "t-3..t+3": [-3, -2, -1, 0, 1, 2, 3],
        "t-6..t+6 c/3h": [-6, -3, 0, 3, 6], "t-2..t+2": [-2, -1, 0, 1, 2],
        "t-12..t+12 c/3h": list(range(-12, 13, 3)),
    }
    ridge = {}
    best = None
    for name, offs in windows.items():
        F = np.concatenate([lagged(Xn, dates, offs), hh], 1)
        preds = ridge_dual(F[fit_idx], target[fit_idx], F[val_idx], lams)
        res = {}
        for lam, pr in preds.items():
            pred = clim[h[val]] + pr.reshape(-1, 70, 35, 4)
            res[lam] = score(pred, Yv, ref)
        lam_b = max(res, key=lambda k: res[k][0])
        ridge[name] = {"lambda": lam_b, "score": round(res[lam_b][0], 5), "cociente": res[lam_b][1],
                       "rmse": res[lam_b][2]}
        if best is None or res[lam_b][0] > best[0]:
            best = (res[lam_b][0], name, clim[h[val]] + preds[lam_b].reshape(-1, 70, 35, 4))
    R["ridge_global_val"] = ridge

    # Techo por truncamiento EOF: si se predijeran perfecto los k primeros coeficientes
    trunc = {}
    for v, name in enumerate(VARS):
        A = anom[..., v].reshape(fit.sum(), -1)
        m = A.mean(0)
        _, _, Vv = np.linalg.svd(A - m, full_matrices=False)
        Av = (Yv[..., v] - ref[..., v]).reshape(len(Yv), -1) - m
        d = np.sqrt(((Yv[..., v] - ref[..., v]) ** 2).mean())
        trunc[name] = {k: round(float(1 - np.sqrt(((Av - Av @ Vv[:k].T @ Vv[:k]) ** 2).mean()) / d), 4)
                       for k in (5, 10, 20, 50, 100, 200)}
    R["techo_truncamiento_eof_1menos_cociente"] = trunc

    # 5. Estructura de residuos del mejor ridge
    res = best[2] - Yv
    R["mejor_ventana"] = best[1]
    # correlación espacial del residuo vs distancia (en celdas WRF ~3 km)
    corr = {}
    for v, name in enumerate(VARS):
        r = res[..., v] - res[..., v].mean(0)
        r = r / (r.std(0) + 1e-9)
        corr[name] = {}
        for lag in (1, 2, 4, 8, 16):
            c1 = (r[:, lag:, :] * r[:, :-lag, :]).mean()
            c2 = (r[:, :, lag:] * r[:, :, :-lag]).mean() if lag < 35 else np.nan
            corr[name][f"{lag * 3}km"] = round(float((c1 + c2) / 2), 3)
    R["residuo_autocorr_espacial"] = corr
    # fracción de la energía del residuo explicada por la media de dominio y por los 10 EOF principales
    frac = {}
    for v, name in enumerate(VARS):
        rr = res[..., v].reshape(len(res), -1)
        tot_e = (rr ** 2).sum()
        sesgo = (rr.mean(0) ** 2).sum() * len(rr)
        dominio = (rr.mean(1) ** 2).sum() * rr.shape[1]
        A = anom[..., v].reshape(fit.sum(), -1)
        _, _, Vv = np.linalg.svd(A - A.mean(0), full_matrices=False)
        top10 = ((rr @ Vv[:10].T) ** 2).sum()
        frac[name] = {"sesgo_fijo_por_pixel": round(float(sesgo / tot_e), 3),
                      "media_de_dominio_por_hora": round(float(dominio / tot_e), 3),
                      "10_eof_principales": round(float(top10 / tot_e), 3)}
    R["residuo_energia"] = frac
    # autocorrelación temporal del residuo de media de dominio entre horas puntuadas consecutivas (3 h) y 24 h
    tv = dates[val]
    acf = {}
    for v, name in enumerate(VARS):
        s = res[..., v].mean((1, 2))
        pv = {d: i for i, d in enumerate(tv)}
        out = {}
        for lag in (3, 6, 24, 48):
            pairs = [(pv[d], pv[d + timedelta(hours=lag)]) for d in tv if d + timedelta(hours=lag) in pv]
            i, j = np.array(pairs).T
            out[f"{lag}h"] = round(float(np.corrcoef(s[i], s[j])[0, 1]), 3)
        acf[name] = out
    R["residuo_dominio_autocorr_temporal"] = acf
    # error por hora y por elevación
    hv = h[val]
    R["ridge_rmse_por_hora_utc"] = {int(k): np.sqrt((res[hv == k] ** 2).mean((0, 1, 2))).round(3).tolist()
                                    for k in range(0, 24, 3)}
    dem = st["dem"]
    bins = [0, 2500, 3500, 4500, 6000]
    rm = np.sqrt((res ** 2).mean(0))
    R["ridge_rmse_por_altura"] = {f"{bins[i]}-{bins[i + 1]}": rm[(dem >= bins[i]) & (dem < bins[i + 1])].mean(0).round(3).tolist()
                                  for i in range(4)}
    R["clim_rmse_por_altura"] = {f"{bins[i]}-{bins[i + 1]}":
                                 np.sqrt(((ref - Yv) ** 2).mean(0))[(dem >= bins[i]) & (dem < bins[i + 1])].mean(0).round(3).tolist()
                                 for i in range(4)}
    np.save(a.salida / "residuo_ridge_val.npy", np.sqrt((res ** 2).mean(0)).astype(np.float32))

    (a.salida / "resultados.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
