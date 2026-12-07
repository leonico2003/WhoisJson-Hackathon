"""Transformaciones del entrenamiento Exp-21-22C, compartidas con el producto."""

import numpy as np
import torch
from torch.nn import functional as F


def smooth2d(a, k=9):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di : di + a.shape[0], dj : dj + a.shape[1]]
    return out / (k * k)


def local_std3(a):
    ap = np.pad(a, 1, mode="edge")
    patches = np.stack(
        [ap[di : di + a.shape[0], dj : dj + a.shape[1]] for di in range(3) for dj in range(3)],
        axis=0,
    )
    return patches.std(axis=0).astype(np.float32)


def dem_laplacian(a):
    ap = np.pad(a, 1, mode="edge")
    center = ap[1:-1, 1:-1]
    neigh = ap[:-2, 1:-1] + ap[2:, 1:-1] + ap[1:-1, :-2] + ap[1:-1, 2:]
    return (4.0 * center - neigh).astype(np.float32)


def thermo_features(X_phys):
    rh = np.clip(X_phys[..., 0], 0.0, 100.0) / 100.0
    tc = X_phys[..., 1] - 273.15
    es = 6.112 * np.exp(np.clip(17.67 * tc / (tc + 243.5), -10.0, 10.0))
    vpd = es * (1.0 - rh)
    q_approx = es * rh
    wspd = np.hypot(X_phys[..., 2], X_phys[..., 3])
    return np.stack([vpd, q_approx, wspd], axis=-1).astype(np.float32)


def gfs_spatial_derivs(X_phys):
    """[div, vort, dT_dx, dT_dy] sobre grilla GFS (eje 1 = Norte->Sur)."""
    T, U, V = X_phys[..., 1], X_phys[..., 2], X_phys[..., 3]
    dT_dy_s, dT_dx = np.gradient(T, axis=(1, 2))
    dU_dy_s, dU_dx = np.gradient(U, axis=(1, 2))
    dV_dy_s, dV_dx = np.gradient(V, axis=(1, 2))
    div = dU_dx + (-dV_dy_s)
    vort = dV_dx - dU_dy_s
    return np.stack([div, vort, dT_dx, -dT_dy_s], axis=-1).astype(np.float32)


def to_logit_rh(arr_np):
    p = np.clip(arr_np / 100.0, 0.005, 0.995)
    return np.log(p / (1.0 - p))


def from_logit_rh(lgt):
    return 100.0 / (1.0 + np.exp(-lgt))


def dl_context_feats(pred_4d):
    t = torch.tensor(pred_4d.transpose(0, 3, 1, 2), dtype=torch.float32)
    m3 = F.avg_pool2d(t[:, 2:4], 3, stride=1, padding=1)
    dT_dy, dT_dx = np.gradient(pred_4d[..., 1], axis=(1, 2))
    extra = np.stack([
        pred_4d[..., 0], pred_4d[..., 1], pred_4d[..., 2], pred_4d[..., 3],
        m3[:, 0].numpy(), m3[:, 1].numpy(),
        dT_dx.astype(np.float32), dT_dy.astype(np.float32),
    ], axis=-1).astype(np.float32)
    return extra.reshape(-1, 8)
