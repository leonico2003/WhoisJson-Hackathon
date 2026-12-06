"""Motor de inferencia oficial de AndesAlerta 3km (Hackathon IA PUCP 2026).

Carga exactamente los mismos pesos generados por `train/submission_notebook.ipynb`
en `models/` (`Exp-21-22C-fp16-100pct`, Kaggle Public LB = 0.50491) y `data/static.npz`,
sin depender de `train.npz`.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from app.gfs_forecast import get_gfs_forecast
except ImportError:
    from gfs_forecast import get_gfs_forecast

VARS = ["RH", "T", "U", "V"]
APP_DIR = Path(__file__).resolve().parent
RAIZ = APP_DIR.parent
MODELS_DIR = RAIZ / "models"
STATIC_PATH = RAIZ / "data" / "static.npz"
GFS_CACHE_PATH = APP_DIR / "gfs_cache.npz"
FORECAST_CACHE_PATH = APP_DIR / "salidas" / "forecast_cache.npz"


# ---------------------------------------------------------------------------
# 1. Arquitecturas (paridad exacta con train/submission_notebook.ipynb)
# ---------------------------------------------------------------------------
class CBAM(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        mid = max(c // r, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(c, mid, 1, bias=False), nn.GELU(), nn.Conv2d(mid, c, 1, bias=False)
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=5, padding=2, bias=False)

    def forward(self, x):
        ch_att = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ch_att
        sp_in = torch.cat([x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True)[0]], dim=1)
        return x * torch.sigmoid(self.spatial(sp_in))


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.0, dilation=1, use_cbam=False):
        super().__init__()
        groups = 8 if out_c % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.cbam = CBAM(out_c) if use_cbam else nn.Identity()
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.gn1(self.conv1(x))))
        h = self.cbam(self.gn2(self.conv2(h)))
        return self.act(h + self.skip(x))


class UNetFamily(nn.Module):
    def __init__(self, in_enc_ch, extra_dec_ch, out_ch=2, c1=24, c2=48, c3=72, dropout=0.15,
                 dilated_enc=True, use_cbam=False, grid=None, dem_static=None):
        super().__init__()
        if dilated_enc:
            self.enc_gfs = nn.Sequential(
                ResBlock(in_enc_ch, c1, use_cbam=use_cbam),
                ResBlock(c1, c1, dilation=2, use_cbam=use_cbam),
                ResBlock(c1, c1, use_cbam=use_cbam),
            )
        else:
            self.enc_gfs = nn.Sequential(
                ResBlock(in_enc_ch, c1, use_cbam=use_cbam),
                ResBlock(c1, c1, use_cbam=use_cbam),
            )
        in_dec = c1 + dem_static.shape[1] + extra_dec_ch
        self.down1 = ResBlock(in_dec, c1, use_cbam=use_cbam)
        self.down2 = ResBlock(c1, c2, dropout=dropout * 0.5, use_cbam=use_cbam)
        self.bottleneck = nn.Sequential(
            ResBlock(c2, c3, dropout=dropout, use_cbam=use_cbam),
            ResBlock(c3, c3, dropout=dropout, use_cbam=use_cbam),
        )
        self.up2 = ResBlock(c3 + c2, c2, use_cbam=use_cbam)
        self.up1 = ResBlock(c2 + c1, c1, use_cbam=use_cbam)
        self.head = nn.Sequential(ResBlock(c1, c1, use_cbam=False), nn.Conv2d(c1, out_ch, 1))
        self.register_buffer("grid", grid)
        self.register_buffer("dem_static", dem_static)

    def forward(self, enc_in, dec_dyn):
        B = enc_in.shape[0]
        f = F.grid_sample(self.enc_gfs(enc_in), self.grid.expand(B, -1, -1, -1), align_corners=True)
        x0 = torch.cat([f, self.dem_static.expand(B, -1, -1, -1), dec_dyn], dim=1)
        s0 = self.down1(x0)
        s1 = self.down2(F.avg_pool2d(s0, 2, ceil_mode=True))
        b = self.bottleneck(F.avg_pool2d(s1, 2, ceil_mode=True))
        u2 = self.up2(torch.cat([F.interpolate(b, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u1).permute(0, 2, 3, 1)


class SpectralConv2d(nn.Module):
    def __init__(self, in_c, out_c, modes1=12, modes2=8):
        super().__init__()
        self.out_c, self.modes1, self.modes2 = out_c, modes1, modes2
        scale = 1.0 / (in_c * out_c)
        self.w1 = nn.Parameter(scale * torch.randn(in_c, out_c, modes1, modes2, 2))
        self.w2 = nn.Parameter(scale * torch.randn(in_c, out_c, modes1, modes2, 2))

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(B, self.out_c, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = min(self.modes1, H // 2), min(self.modes2, W // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], torch.view_as_complex(self.w1[:, :, :m1, :m2]))
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], torch.view_as_complex(self.w2[:, :, :m1, :m2]))
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FNOConvNeXtBlock(nn.Module):
    def __init__(self, c, use_fno=True, modes1=12, modes2=8, dropout=0.15):
        super().__init__()
        self.spec = SpectralConv2d(c, c, modes1=modes1, modes2=modes2) if use_fno else None
        self.dw = nn.Conv2d(c, c, kernel_size=7, padding=3, groups=c, bias=False)
        self.gn = nn.GroupNorm(8, c)
        self.pw1 = nn.Conv2d(c, c * 2, 1, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.pw2 = nn.Conv2d(c * 2, c, 1, bias=False)

    def forward(self, x):
        h = self.dw(x) + (self.spec(x) if self.spec is not None else 0.0)
        return x + self.pw2(self.drop(self.act(self.pw1(self.gn(h)))))


class FNOConvNeXtFamily(nn.Module):
    def __init__(self, in_enc_ch, extra_dec_ch, out_ch=2, width=48, compact=False, dropout=0.15, grid=None, dem_static=None):
        super().__init__()
        self.enc_gfs = nn.Sequential(
            ResBlock(in_enc_ch, width, use_cbam=False),
            ResBlock(width, width, dilation=2, use_cbam=False),
        )
        in_dec = width + dem_static.shape[1] + extra_dec_ch
        self.stem = nn.Sequential(nn.Conv2d(in_dec, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.GELU())
        if compact:
            self.blocks = nn.Sequential(
                FNOConvNeXtBlock(width, True, 8, 6, dropout),
                FNOConvNeXtBlock(width, False, dropout=dropout),
                FNOConvNeXtBlock(width, True, 8, 6, dropout),
                FNOConvNeXtBlock(width, False, dropout=dropout),
            )
        else:
            self.blocks = nn.Sequential(*[FNOConvNeXtBlock(width, True, 12, 8, dropout) for _ in range(4)])
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(8, width), nn.GELU(), nn.Conv2d(width, out_ch, 1))
        self.register_buffer("grid", grid)
        self.register_buffer("dem_static", dem_static)

    def forward(self, enc_in, dec_dyn):
        B = enc_in.shape[0]
        f = F.grid_sample(self.enc_gfs(enc_in), self.grid.expand(B, -1, -1, -1), align_corners=True)
        h = self.stem(torch.cat([f, self.dem_static.expand(B, -1, -1, -1), dec_dyn], dim=1))
        return self.head(self.blocks(h)).permute(0, 2, 3, 1)


class ConvGRUCell(nn.Module):
    def __init__(self, in_c, hid_c, k=3):
        super().__init__()
        p = k // 2
        self.gates = nn.Conv2d(in_c + hid_c, 2 * hid_c, k, padding=p, bias=True)
        self.cand = nn.Conv2d(in_c + hid_c, hid_c, k, padding=p, bias=True)

    def forward(self, x, h):
        r, z = torch.chunk(torch.sigmoid(self.gates(torch.cat([x, h], dim=1))), 2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * n + z * h


class ConvGRUResUNet(nn.Module):
    def __init__(self, seq_in_ch, aux_enc_ch, extra_dec_ch, out_ch=2, hid_c=32, c1=24, c2=48, c3=64,
                 dropout=0.15, grid=None, dem_static=None):
        super().__init__()
        self.hid_c = hid_c
        self.gru = ConvGRUCell(seq_in_ch, hid_c, k=3)
        self.enc_fuse = nn.Sequential(
            ResBlock(hid_c + aux_enc_ch, c1, use_cbam=False),
            ResBlock(c1, c1, dilation=2, use_cbam=False),
        )
        in_dec = c1 + dem_static.shape[1] + extra_dec_ch
        self.down1 = ResBlock(in_dec, c1)
        self.down2 = ResBlock(c1, c2, dropout=dropout * 0.5)
        self.bottleneck = nn.Sequential(ResBlock(c2, c3, dropout=dropout), ResBlock(c3, c3, dropout=dropout))
        self.up2 = ResBlock(c3 + c2, c2)
        self.up1 = ResBlock(c2 + c1, c1)
        self.head = nn.Sequential(ResBlock(c1, c1), nn.Conv2d(c1, out_ch, 1))
        self.register_buffer("grid", grid)
        self.register_buffer("dem_static", dem_static)

    def forward(self, seq_x, aux_enc, dec_dyn):
        B, T, _, H, W = seq_x.shape
        h = torch.zeros(B, self.hid_c, H, W, dtype=seq_x.dtype, device=seq_x.device)
        for t_idx in range(T):
            h = self.gru(seq_x[:, t_idx], h)
        f = F.grid_sample(self.enc_fuse(torch.cat([h, aux_enc], dim=1)), self.grid.expand(B, -1, -1, -1), align_corners=True)
        x0 = torch.cat([f, self.dem_static.expand(B, -1, -1, -1), dec_dyn], dim=1)
        s0 = self.down1(x0)
        s1 = self.down2(F.avg_pool2d(s0, 2, ceil_mode=True))
        b = self.bottleneck(F.avg_pool2d(s1, 2, ceil_mode=True))
        u2 = self.up2(torch.cat([F.interpolate(b, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u1).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# 2. Features físicos causales (idénticos al notebook de Kaggle)
# ---------------------------------------------------------------------------
def hour_utc(t) -> np.ndarray:
    return np.array([int(str(s)[8:10]) for s in t], dtype=np.int64)


def build_lags(X: np.ndarray, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = {str(s): i for i, s in enumerate(t)}
    dt_objs = [datetime.strptime(str(s), "%Y%m%d%H") for s in t]

    def lookup(delta_h: int) -> np.ndarray:
        out = np.empty_like(X)
        for i, dt in enumerate(dt_objs):
            key = (dt - timedelta(hours=delta_h)).strftime("%Y%m%d%H")
            j = pos.get(key)
            if j is None:
                for step in range(1, delta_h + 1):
                    k2 = (dt - timedelta(hours=delta_h - step)).strftime("%Y%m%d%H")
                    j = pos.get(k2)
                    if j is not None:
                        break
            out[i] = X[i if j is None else j]
        return out

    W = np.stack([lookup(2), lookup(1), X], axis=1)
    return W, lookup(3), lookup(6)


def smooth2d(a: np.ndarray, k: int = 9) -> np.ndarray:
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di:di + a.shape[0], dj:dj + a.shape[1]]
    return out / (k * k)


def local_std3(a: np.ndarray) -> np.ndarray:
    ap = np.pad(a, 1, mode="edge")
    s1 = np.zeros_like(a, dtype=np.float32)
    s2 = np.zeros_like(a, dtype=np.float32)
    for di in range(3):
        for dj in range(3):
            patch = ap[di:di + a.shape[0], dj:dj + a.shape[1]]
            s1 += patch
            s2 += patch * patch
    return np.sqrt(np.maximum(s2 / 9.0 - (s1 / 9.0) ** 2, 0.0)).astype(np.float32)


def dem_laplacian(a: np.ndarray) -> np.ndarray:
    ap = np.pad(a, 1, mode="edge")
    return (ap[:-2, 1:-1] + ap[2:, 1:-1] + ap[1:-1, :-2] + ap[1:-1, 2:] - 4.0 * a).astype(np.float32)


def thermo_features(X_phys: np.ndarray) -> np.ndarray:
    rh = np.clip(X_phys[..., 0], 0.0, 100.0)
    t_c = X_phys[..., 1] - 273.15
    u, v = X_phys[..., 2], X_phys[..., 3]
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(t_c + 243.5, 1.0))
    ea = (rh / 100.0) * es
    vpd = np.maximum(es - ea, 0.0)
    wspd = np.hypot(u, v)
    return np.stack([vpd, ea, wspd], axis=-1).astype(np.float32)


def gfs_spatial_derivs(X_phys: np.ndarray) -> np.ndarray:
    T, U, V = X_phys[..., 1], X_phys[..., 2], X_phys[..., 3]
    dU_dy, dU_dx = np.gradient(U, axis=(1, 2))
    dV_dy, dV_dx = np.gradient(V, axis=(1, 2))
    dT_dy, dT_dx = np.gradient(T, axis=(1, 2))
    div = dU_dx - dV_dy
    vort = dV_dx + dU_dy
    return np.stack([div, vort, dT_dx, -dT_dy], axis=-1).astype(np.float32)


def to_logit_rh(arr_np: np.ndarray) -> np.ndarray:
    p = np.clip(arr_np / 100.0, 0.005, 0.995)
    return np.log(p / (1.0 - p))


def from_logit_rh(lgt: np.ndarray) -> np.ndarray:
    return 100.0 / (1.0 + np.exp(-lgt))


def dl_context_feats(pred_4d: np.ndarray) -> np.ndarray:
    t = torch.tensor(pred_4d.transpose(0, 3, 1, 2), dtype=torch.float32)
    m3 = F.avg_pool2d(t[:, 2:4], 3, stride=1, padding=1)
    dT_dy, dT_dx = np.gradient(pred_4d[..., 1], axis=(1, 2))
    extra = np.stack([
        pred_4d[..., 0], pred_4d[..., 1], pred_4d[..., 2], pred_4d[..., 3],
        m3[:, 0].numpy(), m3[:, 1].numpy(),
        dT_dx.astype(np.float32), dT_dy.astype(np.float32),
    ], axis=-1).astype(np.float32)
    return extra.reshape(-1, 8)


# ---------------------------------------------------------------------------
# 3. Predictor consolidado (carga models/ una sola vez)
# ---------------------------------------------------------------------------
class DownscalingPredictor:
    def __init__(self, models_dir: Path = MODELS_DIR, static_path: Path = STATIC_PATH, device: str | None = None):
        self.models_dir = Path(models_dir)
        self.static_path = Path(static_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not self.static_path.exists():
            raise FileNotFoundError(f"No se encontró {self.static_path}")
        if not (self.models_dir / "bundle_config.json").exists():
            raise FileNotFoundError(f"No se encontró {self.models_dir / 'bundle_config.json'}")

        self.cfg = json.loads((self.models_dir / "bundle_config.json").read_text(encoding="utf-8"))
        st = np.load(self.static_path)
        self.dem = st["dem"].astype(np.float32)
        self.wrf_lats = st["wrf_lats"].astype(np.float32)
        self.wrf_lons = st["wrf_lons"].astype(np.float32)
        glat, glon = st["gfs_lats"], st["gfs_lons"]

        LAT, LON = np.meshgrid(self.wrf_lats, self.wrf_lons, indexing="ij")
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
        self.GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=self.device)

        dem_n = ((self.dem - self.dem.mean()) / self.dem.std()).astype(np.float32)
        gy_dem, gx_dem = np.gradient(self.dem)
        dx_n = (gx_dem / (gx_dem.std() + 1e-6)).astype(np.float32)
        dy_n = (gy_dem / (gy_dem.std() + 1e-6)).astype(np.float32)
        dem_rel = self.dem - smooth2d(self.dem, k=9)
        dem_rel_n = ((dem_rel - dem_rel.mean()) / (dem_rel.std() + 1e-6)).astype(np.float32)
        lat_n = ((LAT - LAT.mean()) / (LAT.std() + 1e-6)).astype(np.float32)
        lon_n = ((LON - LON.mean()) / (LON.std() + 1e-6)).astype(np.float32)
        lap = dem_laplacian(self.dem)
        lap_n = ((lap - lap.mean()) / (lap.std() + 1e-6)).astype(np.float32)
        std3 = local_std3(self.dem)
        std3_n = ((std3 - std3.mean()) / (std3.std() + 1e-6)).astype(np.float32)

        self.DEM_8_NP = np.stack([dem_n, dx_n, dy_n, dem_rel_n, lat_n, lon_n, lap_n, std3_n], axis=0)[None]
        self.DEM_STATIC_6 = torch.tensor(self.DEM_8_NP[:, :6], dtype=torch.float32, device=self.device)
        self.DEM_STATIC_8 = torch.tensor(self.DEM_8_NP, dtype=torch.float32, device=self.device)
        self.dx_norm = torch.tensor(dx_n[None, None], dtype=torch.float32, device=self.device)
        self.dy_norm = torch.tensor(dy_n[None, None], dtype=torch.float32, device=self.device)

        # Cargar stats.pt
        stats = torch.load(self.models_dir / "stats.pt", map_location="cpu", weights_only=False)
        self.clim_trn = np.asarray(stats["clim_trn"], dtype=np.float32)
        self.clim_120 = np.asarray(stats["clim_120"], dtype=np.float32)
        self.clim_25 = np.asarray(stats["clim_25"], dtype=np.float32)
        self.clim_rmse_trn = np.asarray(stats["clim_rmse_trn"], dtype=np.float32)
        self.pix_bias_mj = np.asarray(stats["pix_bias_mj"], dtype=np.float32)
        self.mu_x, self.sd_x = np.asarray(stats["mu_x"], dtype=np.float32), np.asarray(stats["sd_x"], dtype=np.float32)
        self.mu_th, self.sd_th = np.asarray(stats["mu_th"], dtype=np.float32), np.asarray(stats["sd_th"], dtype=np.float32)
        self.mu_gd, self.sd_gd = np.asarray(stats["mu_gd"], dtype=np.float32), np.asarray(stats["sd_gd"], dtype=np.float32)
        self.sd_d1 = np.asarray(stats["sd_d1"], dtype=np.float32)
        self.sd_d3 = np.asarray(stats["sd_d3"], dtype=np.float32)
        self.sd_d6 = np.asarray(stats["sd_d6"], dtype=np.float32)

        self.MU_X, self.SD_X = self._to_t(self.mu_x), self._to_t(self.sd_x)
        self.MU_TH, self.SD_TH = self._to_t(self.mu_th), self._to_t(self.sd_th)
        self.MU_GD, self.SD_GD = self._to_t(self.mu_gd), self._to_t(self.sd_gd)
        self.SD_D1, self.SD_D3, self.SD_D6 = self._to_t(self.sd_d1), self._to_t(self.sd_d3), self._to_t(self.sd_d6)
        self.CLIM_WD = self._to_t(self.clim_trn[..., [2, 3]])
        self.CLIM_120_WD = self._to_t(self.clim_120[..., [2, 3]])
        self.CLIM_25_WD = self._to_t(self.clim_25[..., [2, 3]])
        self.CRMSE_ALL = self._to_t(self.clim_rmse_trn)

        # Cargar árboles LightGBM
        self.bst_dir_rh = lgb.Booster(model_file=str(self.models_dir / "lgbm_direct_RH.txt"))
        self.bst_elev_rh = [
            lgb.Booster(model_file=str(self.models_dir / f"elev_spec_RH_b{eb}.txt")) for eb in (0, 1, 2)
        ]
        self.bst_stack_u = lgb.Booster(model_file=str(self.models_dir / "lgbm_stack_U.txt"))
        self.bst_stack_v = lgb.Booster(model_file=str(self.models_dir / "lgbm_stack_V.txt"))

        # Precomputar índice de análogos RH (desde models/analog_rh.pt, sin train.npz)
        abank = torch.load(self.models_dir / "analog_rh.pt", map_location="cpu", weights_only=False)
        X_bank = abank["X"].numpy().astype(np.float32)
        t_bank = np.asarray(abank["times"], dtype=str)
        _, Xm3_bank, _ = build_lags(X_bank, t_bank)
        Xf_b = X_bank.reshape(len(X_bank), -1)
        Df_b = (X_bank - Xm3_bank).reshape(len(X_bank), -1)
        self._an_mu_x = Xf_b.mean(0).astype(np.float32)
        self._an_sd_x = (Xf_b.std(0) + 1e-6).astype(np.float32)
        self._an_mu_d = Df_b.mean(0).astype(np.float32)
        self._an_sd_d = (Df_b.std(0) + 1e-6).astype(np.float32)
        self._an_Z_b = np.concatenate(
            [(Xf_b - self._an_mu_x) / self._an_sd_x, 0.5 * (Df_b - self._an_mu_d) / self._an_sd_d], axis=1
        ).astype(np.float32)
        self._an_Y_rh = abank["Y_rh_u8"].numpy().astype(np.float32) / 2.55
        self._an_h_b = hour_utc(t_bank)

        # Cargar los 33 checkpoints neuronales fp16 -> fp32 en memoria (para inferencia rápida)
        self._dl_specs = [
            ("resunet_thermo",    "resunet", "thermo", self.CLIM_WD),
            ("resunet_wind",      "resunet", "wind",   self.CLIM_WD),
            ("cbam_thermo",       "cbam",    "thermo", self.CLIM_WD),
            ("cbam_wind",         "cbam",    "wind",   self.CLIM_WD),
            ("fno_thermo",        "fno",     "thermo", self.CLIM_WD),
            ("convgru_thermo",    "convgru", "thermo", self.CLIM_WD),
            ("convgru_wind",      "convgru", "wind",   self.CLIM_WD),
            ("convgru_rec_wind",  "convgru", "wind",   self.CLIM_120_WD),
            ("convgru_hl25_wind", "convgru", "wind",   self.CLIM_25_WD),
            ("joint4_fno",        "fno",     "joint4", self.CLIM_25_WD),
            ("joint4_convgru",    "convgru", "joint4", self.CLIM_25_WD),
        ]
        self._models: dict[str, list[nn.Module]] = {}
        for kname, fam, tgt, _ in self._dl_specs:
            ms = []
            for fname in self.cfg["models"][kname]:
                m = self._build_model(fam, tgt)
                sd = torch.load(self.models_dir / fname, map_location=self.device, weights_only=True)
                m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
                m.eval()
                ms.append(m)
            self._models[kname] = ms

        self.total_mb = sum(p.stat().st_size for p in self.models_dir.iterdir() if p.is_file()) / (1024 * 1024)
        self.last_latency_s: float | None = None

    def _to_t(self, a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=self.device)

    def _build_model(self, family: str, target: str) -> nn.Module:
        is_th = target == "thermo"
        if target == "joint4":
            if family == "fno":
                return FNOConvNeXtFamily(37, 17, out_ch=4, width=48, compact=False, dropout=0.18,
                                         grid=self.GRID, dem_static=self.DEM_STATIC_8).to(self.device)
            return ConvGRUResUNet(6, 19, 17, out_ch=4, hid_c=40, c1=32, c2=56, c3=80, dropout=0.18,
                                  grid=self.GRID, dem_static=self.DEM_STATIC_8).to(self.device)
        if family == "resunet":
            return UNetFamily(25 if is_th else 31, 9 if is_th else 11, 2, 24, 48, 72,
                              dropout=0.15 if is_th else 0.20, dilated_enc=(not is_th), use_cbam=False,
                              grid=self.GRID, dem_static=self.DEM_STATIC_6).to(self.device)
        if family == "cbam":
            return UNetFamily(29 if is_th else 35, 13 if is_th else 15, 2, 24, 48, 72,
                              dropout=0.15 if is_th else 0.20, dilated_enc=(not is_th), use_cbam=True,
                              grid=self.GRID, dem_static=self.DEM_STATIC_8).to(self.device)
        if family == "fno":
            return FNOConvNeXtFamily(29, 13, 2, width=32, compact=True, dropout=0.15,
                                     grid=self.GRID, dem_static=self.DEM_STATIC_8).to(self.device)
        return ConvGRUResUNet(6, 11 if is_th else 17, 13 if is_th else 15, 2,
                              hid_c=32, c1=24, c2=48, c3=64,
                              dropout=0.15 if is_th else 0.20, grid=self.GRID, dem_static=self.DEM_STATIC_8).to(self.device)

    def _make_inputs(self, W_b, Xm3_b, Xm6_b, th_b, gd_b, t_b, family, target, clim_wd_t):
        B = len(W_b)
        Wn = self._to_t((W_b - self.mu_x) / self.sd_x)
        h = torch.tensor(hour_utc(t_b), dtype=torch.long, device=self.device)
        ang = 2 * np.pi * h.float() / 24.0
        sin_h = torch.sin(ang)[:, None, None, None]
        cos_h = torch.cos(ang)[:, None, None, None]
        hh = torch.cat([sin_h, cos_h], dim=1).expand(B, 2, 17, 13)
        d1 = (self._to_t(W_b[:, 2] - W_b[:, 1]) / self.SD_D1).permute(0, 3, 1, 2)
        d3 = (self._to_t(W_b[:, 2] - Xm3_b) / self.SD_D3).permute(0, 3, 1, 2)
        xm6_n = ((self._to_t(Xm6_b) - self.MU_X) / self.SD_X).permute(0, 3, 1, 2)
        d6 = (self._to_t(W_b[:, 2] - Xm6_b) / self.SD_D6).permute(0, 3, 1, 2)
        th_n = ((self._to_t(th_b) - self.MU_TH) / self.SD_TH).permute(0, 3, 1, 2)
        gd_n = ((self._to_t(gd_b) - self.MU_GD) / self.SD_GD).permute(0, 3, 1, 2)

        gb = self.GRID.expand(B, -1, -1, -1)
        g70 = F.grid_sample(Wn[:, 2].permute(0, 3, 1, 2), gb, align_corners=True)
        th_70 = F.grid_sample(th_n, gb, align_corners=True)
        gd_70 = F.grid_sample(gd_n, gb, align_corners=True)
        u_n, v_n = g70[:, 2:3], g70[:, 3:4]
        up = u_n * self.dx_norm + v_n * self.dy_norm
        ch = u_n * self.dy_norm - v_n * self.dx_norm
        diu = torch.cat([sin_h * self.dx_norm, sin_h * self.dy_norm, cos_h * self.dx_norm, cos_h * self.dy_norm], dim=1)

        if target == "joint4":
            base = torch.cat([(g70.permute(0, 2, 3, 1) * self.SD_X + self.MU_X)[..., :2], clim_wd_t[h]], dim=-1)
            dec_dyn = torch.cat([g70, up, ch, th_70, diu, gd_70], dim=1)
            if family == "convgru":
                raw_seq = np.stack([Xm6_b, Xm3_b, W_b[:, 0], W_b[:, 1], W_b[:, 2]], axis=1)
                seq_n = (self._to_t(raw_seq) - self.MU_X) / self.SD_X
                steps = []
                for k, dt_h in enumerate([-6, -3, -2, -1, 0]):
                    ak = 2 * np.pi * ((h.float() + dt_h) % 24.0) / 24.0
                    hh_k = torch.cat([torch.sin(ak)[:, None, None, None], torch.cos(ak)[:, None, None, None]], 1).expand(B, 2, 17, 13)
                    steps.append(torch.cat([seq_n[:, k].permute(0, 3, 1, 2), hh_k], dim=1))
                return (torch.stack(steps, dim=1), torch.cat([d1, d3, d6, th_n, gd_n], dim=1), dec_dyn), base
            x_seq = Wn.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            return (torch.cat([x_seq, hh, d1, d3, xm6_n, d6, th_n, gd_n], dim=1), dec_dyn), base

        is_th = target == "thermo"
        base = (g70.permute(0, 2, 3, 1) * self.SD_X + self.MU_X)[..., :2] if is_th else clim_wd_t[h]

        if family == "resunet":
            x_seq = Wn.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            if is_th:
                return (torch.cat([x_seq, hh, d1, d3, th_n], dim=1), torch.cat([g70, up, ch, th_70], dim=1)), base
            return (torch.cat([x_seq, hh, d1, d3, xm6_n, d6, th_n[:, 2:3]], dim=1), torch.cat([g70, up, ch, th_70[:, 2:3], diu], dim=1)), base

        if family in ("cbam", "fno"):
            x_seq = Wn.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            if is_th:
                return (torch.cat([x_seq, hh, d1, d3, th_n, gd_n], dim=1), torch.cat([g70, up, ch, th_70, gd_70], dim=1)), base
            return (torch.cat([x_seq, hh, d1, d3, xm6_n, d6, th_n[:, 2:3], gd_n], dim=1), torch.cat([g70, up, ch, th_70[:, 2:3], diu, gd_70], dim=1)), base

        raw_seq = np.stack([Xm6_b, Xm3_b, W_b[:, 0], W_b[:, 1], W_b[:, 2]], axis=1)
        seq_n = (self._to_t(raw_seq) - self.MU_X) / self.SD_X
        steps = []
        for k, dt_h in enumerate([-6, -3, -2, -1, 0]):
            ak = 2 * np.pi * ((h.float() + dt_h) % 24.0) / 24.0
            hh_k = torch.cat([torch.sin(ak)[:, None, None, None], torch.cos(ak)[:, None, None, None]], 1).expand(B, 2, 17, 13)
            steps.append(torch.cat([seq_n[:, k].permute(0, 3, 1, 2), hh_k], dim=1))
        seq_x = torch.stack(steps, dim=1)
        if is_th:
            return (seq_x, torch.cat([d1, d3, th_n], dim=1), torch.cat([g70, up, ch, th_70, gd_70], dim=1)), base
        return (seq_x, torch.cat([d1, d3, d6, th_n[:, 2:3], gd_n], dim=1), torch.cat([g70, up, ch, th_70[:, 2:3], diu, gd_70], dim=1)), base

    def _build_tabular(self, X, W3, Xm3, Xm6, th, gd, times):
        N, H, W = len(X), 70, 35
        dx_np, dy_np = self.DEM_8_NP[0, 1:2], self.DEM_8_NP[0, 2:3]
        dem_n_np, std3_n_np = self.DEM_8_NP[:, 0:1], self.DEM_8_NP[:, 7:8]
        dem_km_np = (self.dem[None, None] / 1000.0).astype(np.float32)

        with torch.no_grad():
            g_cur = self._to_t(X).permute(0, 3, 1, 2)
            g_m1 = self._to_t(W3[:, 1]).permute(0, 3, 1, 2)
            g_m3 = self._to_t(Xm3).permute(0, 3, 1, 2)
            g_m6 = self._to_t(Xm6).permute(0, 3, 1, 2)
            th_t = self._to_t(th).permute(0, 3, 1, 2)
            gd_t = self._to_t(gd).permute(0, 3, 1, 2)
            gb = self.GRID.expand(N, -1, -1, -1)
            g70 = F.grid_sample(g_cur, gb, align_corners=True)
            d1_70 = F.grid_sample(g_cur - g_m1, gb, align_corners=True).cpu().numpy()
            d3_70 = F.grid_sample(g_cur - g_m3, gb, align_corners=True).cpu().numpy()
            d6_70 = F.grid_sample(g_cur - g_m6, gb, align_corners=True).cpu().numpy()
            th70 = F.grid_sample(th_t, gb, align_corners=True).cpu().numpy()
            gd70 = F.grid_sample(gd_t, gb, align_corners=True).cpu().numpy()
            g70_np = g70.cpu().numpy()

        hh = hour_utc(times)
        ang1 = 2 * np.pi * hh.astype(np.float32) / 24.0
        ang2 = 4 * np.pi * hh.astype(np.float32) / 24.0
        sin_h = np.broadcast_to(np.sin(ang1)[:, None, None, None], (N, 1, H, W))
        cos_h = np.broadcast_to(np.cos(ang1)[:, None, None, None], (N, 1, H, W))
        sin_2h = np.broadcast_to(np.sin(ang2)[:, None, None, None], (N, 1, H, W))
        cos_2h = np.broadcast_to(np.cos(ang2)[:, None, None, None], (N, 1, H, W))
        dem_b = np.broadcast_to(self.DEM_8_NP, (N, 8, H, W))
        dem_km_b = np.broadcast_to(dem_km_np, (N, 1, H, W))

        u_g, v_g = g70_np[:, 2:3], g70_np[:, 3:4]
        up, ch = u_g * dx_np + v_g * dy_np, u_g * dy_np - v_g * dx_np
        rh_x_dem = (g70_np[:, 0:1] / 100.0) * dem_n_np
        t_x_dem = ((g70_np[:, 1:2] - 285.0) / 10.0) * dem_n_np
        vpd_x_dem = th70[:, 0:1] * dem_n_np
        u_x_std, v_x_std = u_g * std3_n_np, v_g * std3_n_np

        blk31 = np.concatenate([g70_np, d1_70, d3_70, th70, gd70, up, ch, sin_h, cos_h, dem_b], axis=1).astype(np.float32)
        blk43 = np.concatenate([
            g70_np, d1_70, d3_70, d6_70, th70, gd70, up, ch, sin_h, cos_h, sin_2h, cos_2h,
            dem_b, dem_km_b, rh_x_dem, t_x_dem, vpd_x_dem, u_x_std, v_x_std,
        ], axis=1).astype(np.float32)

        g70_phys = g70_np.transpose(0, 2, 3, 1).astype(np.float32)  # (N, 70, 35, 4)
        return (
            blk31.transpose(0, 2, 3, 1).reshape(-1, 31),
            blk43.transpose(0, 2, 3, 1).reshape(-1, 43),
            g70_phys,
        )

    def _run_analog_rh(self, X, Xm3, times, K=25, dh_win=1, temp=2.5) -> np.ndarray:
        Xf_q = X.reshape(len(X), -1)
        Df_q = (X - Xm3).reshape(len(X), -1)
        Z_q = np.concatenate([(Xf_q - self._an_mu_x) / self._an_sd_x, 0.5 * (Df_q - self._an_mu_d) / self._an_sd_d], axis=1)
        h_q = hour_utc(times)
        out = np.empty((len(X), 70, 35), dtype=np.float32)
        for iq in range(len(X)):
            dh = np.abs(self._an_h_b - h_q[iq])
            dh = np.minimum(dh, 24 - dh)
            cand = np.where(dh <= dh_win)[0]
            d2 = ((self._an_Z_b[cand] - Z_q[iq]) ** 2).mean(1)
            ti = np.argsort(d2)[:K]
            wk = np.exp(-d2[ti] * temp)
            wk /= wk.sum()
            out[iq] = (self._an_Y_rh[cand[ti]] * wk[:, None, None]).sum(0)
        return out

    def predict(self, X: np.ndarray, times, trim_prefix: int = 0) -> dict[str, Any]:
        """Ejecuta el ensamble completo sobre X: (H, 17, 13, 4) y times: (H,)."""
        t0 = time.time()
        X = np.asarray(X, dtype=np.float32)
        times = np.asarray(times, dtype=str)
        W, Xm3, Xm6 = build_lags(X, times)
        th = thermo_features(X)
        gd = gfs_spatial_derivs(X)

        if trim_prefix > 0 and trim_prefix < len(X):
            X, times = X[trim_prefix:], times[trim_prefix:]
            W, Xm3, Xm6 = W[trim_prefix:], Xm3[trim_prefix:], Xm6[trim_prefix:]
            th, gd = th[trim_prefix:], gd[trim_prefix:]

        N = len(X)
        preds_dl: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for kname, fam, tgt, clim_wd_t in self._dl_specs:
                crmse_sub = self.CRMSE_ALL if tgt == "joint4" else (self.CRMSE_ALL[[0, 1]] if tgt == "thermo" else self.CRMSE_ALL[[2, 3]])
                seed_outs = []
                for m in self._models[kname]:
                    chunks = []
                    for s in range(0, N, 64):
                        inps, base = self._make_inputs(W[s:s + 64], Xm3[s:s + 64], Xm6[s:s + 64],
                                                       th[s:s + 64], gd[s:s + 64], times[s:s + 64],
                                                       fam, tgt, clim_wd_t)
                        p = base + m(*inps) * crmse_sub
                        if tgt in ("thermo", "joint4"):
                            p = torch.cat([p[..., :1].clamp(0.0, 100.0), p[..., 1:]], dim=-1)
                        chunks.append(p.cpu().numpy())
                    seed_outs.append(np.concatenate(chunks, axis=0))
                preds_dl[kname] = np.mean(seed_outs, axis=0).astype(np.float32)

        # Combinación DL exacta (bundle_config.json)
        pth_10c = (0.30 * preds_dl["resunet_thermo"] + 0.20 * preds_dl["cbam_thermo"]
                   + 0.30 * preds_dl["fno_thermo"] + 0.20 * preds_dl["convgru_thermo"])
        pwd_no = (0.27 * preds_dl["resunet_wind"] + 0.21 * preds_dl["cbam_wind"]
                  + 0.24 * preds_dl["convgru_wind"] + 0.28 * preds_dl["convgru_rec_wind"])
        pth_dl = 0.74 * pth_10c + 0.14 * preds_dl["joint4_fno"][..., :2] + 0.12 * preds_dl["joint4_convgru"][..., :2]
        pwd_dl = 0.42 * pwd_no + 0.16 * preds_dl["convgru_hl25_wind"] + 0.30 * preds_dl["joint4_fno"][..., 2:] + 0.12 * preds_dl["joint4_convgru"][..., 2:]
        p_dl_4d = np.concatenate([pth_dl, pwd_dl], axis=-1)

        # Dispersión entre familias neuronales (incertidumbre física del ensamble)
        th_stack = np.stack([
            preds_dl["resunet_thermo"], preds_dl["cbam_thermo"], preds_dl["fno_thermo"],
            preds_dl["convgru_thermo"], preds_dl["joint4_fno"][..., :2], preds_dl["joint4_convgru"][..., :2],
        ], axis=0)
        wd_stack = np.stack([
            preds_dl["resunet_wind"], preds_dl["cbam_wind"], preds_dl["convgru_wind"],
            preds_dl["convgru_rec_wind"], preds_dl["convgru_hl25_wind"],
            preds_dl["joint4_fno"][..., 2:], preds_dl["joint4_convgru"][..., 2:],
        ], axis=0)
        uncertainty = np.concatenate([th_stack.std(axis=0), wd_stack.std(axis=0)], axis=-1).astype(np.float32)

        # Árboles LightGBM + Elev-Spec RH + Stack U/V
        Xtab31, Xtab43, g70_phys = self._build_tabular(X, W, Xm3, Xm6, th, gd, times)
        pred_lgbm_rh = np.clip(g70_phys[..., 0] + self.bst_dir_rh.predict(Xtab31).reshape(N, 70, 35), 0.0, 100.0)

        dem_1d = self.dem.reshape(-1)
        eb_q = np.tile(np.where(dem_1d < 2500, 0, np.where(dem_1d <= 4500, 1, 2)), N)
        pred_elev_flat = np.empty(len(Xtab43), dtype=np.float32)
        for eb in (0, 1, 2):
            idx_eb = np.where(eb_q == eb)[0]
            pred_elev_flat[idx_eb] = self.bst_elev_rh[eb].predict(Xtab43[idx_eb])
        pred_elev_rh = np.clip(g70_phys[..., 0] + pred_elev_flat.reshape(N, 70, 35), 0.0, 100.0)

        Xstk = np.concatenate([Xtab31, dl_context_feats(p_dl_4d)], axis=1)
        res_u = self.bst_stack_u.predict(Xstk).reshape(N, 70, 35)
        res_v = self.bst_stack_v.predict(Xstk).reshape(N, 70, 35)

        # Análogos RH
        analog_rh = self._run_analog_rh(X, Xm3, times, K=25, dh_win=1, temp=2.5)

        # Mezcla final exacta Exp-21 + logit(RH)
        rh_tree = 0.55 * pred_elev_rh + 0.45 * pred_lgbm_rh
        p_rh = np.clip(from_logit_rh(0.76 * to_logit_rh(pth_dl[..., 0]) + 0.08 * to_logit_rh(rh_tree) + 0.16 * to_logit_rh(analog_rh)), 0.0, 100.0)
        p_t = pth_dl[..., 1] + 0.10 * self.pix_bias_mj[None, ..., 1]
        p_u = pwd_dl[..., 0] + 0.18 * res_u + 0.08 * self.pix_bias_mj[None, ..., 2]
        p_v = pwd_dl[..., 1] + 0.18 * res_v

        Y_out = np.stack([p_rh, p_t, p_u, p_v], axis=-1).astype(np.float32)
        latency_s = float(time.time() - t0)
        self.last_latency_s = latency_s
        return {
            "Y": Y_out,
            "uncertainty": uncertainty,
            "gfs_interp": g70_phys,
            "times": times,
            "latency_s": latency_s,
            "device": self.device,
        }

    def get_or_run_forecast(
        self,
        forecast_hours: int = 48,
        past_hours: int = 6,
        cache_max_age_h: float = 3.0,
        force_refresh: bool = False,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Obtiene GFS (con caché obligatoria) y corre inferencia (con caché de salida)."""
        if start_date:
            X, times = get_gfs_forecast(start_date=start_date, end_date=end_date or start_date)
            res = self.predict(X, times, trim_prefix=0)
            res["gfs_source"] = f"historical:{start_date}..{end_date or start_date}"
            res["gfs_cache_age_h"] = 0.0
            return res

        cache_age_h = None
        if GFS_CACHE_PATH.exists():
            cache_age_h = (time.time() - GFS_CACHE_PATH.stat().st_mtime) / 3600.0

        try:
            max_age = 0.0 if force_refresh else cache_max_age_h
            X, times = get_gfs_forecast(
                forecast_hours=forecast_hours,
                past_hours=past_hours,
                cache_path=str(GFS_CACHE_PATH),
                cache_max_age_h=max_age,
            )
            gfs_source = "open-meteo-gfs"
        except Exception as exc:
            if not GFS_CACHE_PATH.exists():
                raise RuntimeError(f"Sin conexión a Open-Meteo y sin caché local {GFS_CACHE_PATH}: {exc}") from exc
            d = np.load(GFS_CACHE_PATH)
            X, times = d["X"], d["times"]
            gfs_source = "offline-cache-fallback"

        cache_age_h = (time.time() - GFS_CACHE_PATH.stat().st_mtime) / 3600.0 if GFS_CACHE_PATH.exists() else 0.0
        trim = min(past_hours, max(len(X) - forecast_hours, 0)) if len(X) > forecast_hours else 0
        target_times = np.asarray(times[trim:], dtype=str)
        sig = f"{self.cfg['version']}|{target_times[0]}|{target_times[-1]}|{len(target_times)}"

        if not force_refresh and FORECAST_CACHE_PATH.exists():
            try:
                fc = np.load(FORECAST_CACHE_PATH, allow_pickle=False)
                if str(fc["sig"].item()) == sig:
                    return {
                        "Y": fc["Y"].astype(np.float32),
                        "uncertainty": fc["uncertainty"].astype(np.float32),
                        "gfs_interp": fc["gfs_interp"].astype(np.float32),
                        "times": fc["times"].astype(str),
                        "latency_s": float(fc["latency_s"].item()),
                        "device": self.device,
                        "gfs_source": gfs_source,
                        "gfs_cache_age_h": round(cache_age_h, 2),
                        "from_forecast_cache": True,
                    }
            except Exception:
                pass

        res = self.predict(X, times, trim_prefix=trim)
        FORECAST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            FORECAST_CACHE_PATH,
            sig=np.array(sig),
            Y=res["Y"],
            uncertainty=res["uncertainty"],
            gfs_interp=res["gfs_interp"],
            times=res["times"],
            latency_s=np.array(res["latency_s"], dtype=np.float32),
        )
        res["gfs_source"] = gfs_source
        res["gfs_cache_age_h"] = round(cache_age_h, 2)
        res["from_forecast_cache"] = False
        return res


if __name__ == "__main__":
    p = DownscalingPredictor()
    out = p.get_or_run_forecast(forecast_hours=24, past_hours=6, cache_max_age_h=24.0)
    print(f"Predictor OK ({p.cfg['version']}, {p.total_mb:.2f} MB, dev={out['device']})")
    print(f"  Y={out['Y'].shape} | latencia={out['latency_s']:.2f}s | fuente={out['gfs_source']} | cache_age={out['gfs_cache_age_h']}h")
    print(f"  T (°C): min={out['Y'][...,1].min()-273.15:.1f}, max={out['Y'][...,1].max()-273.15:.1f}")
    print(f"  RH (%): min={out['Y'][...,0].min():.1f}, max={out['Y'][...,0].max():.1f}")
    wspd = np.hypot(out["Y"][..., 2], out["Y"][..., 3])
    print(f"  |V| (m/s): mean={wspd.mean():.2f}, max={wspd.max():.2f}")
