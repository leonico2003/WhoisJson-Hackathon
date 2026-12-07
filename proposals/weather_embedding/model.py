"""Regresión de mapas WRF sobre componentes principales de las anomalías GFS."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from app.downscaling import GFS_SHAPE, WRF_SHAPE, remap_grid


class WeatherAverage(nn.Module):
    window_size = 3

    def __init__(self, members):
        super().__init__()
        if len(members) != 3 or any(m.window_size != self.window_size for m in members):
            raise ValueError("Se requieren tres miembros con ventana de tres horas.")
        self.members = nn.ModuleList(members)

    @property
    def grid(self):
        return self.members[0].grid

    def forward(self, windows, hours):
        # El entrenamiento usa convoluciones FP32 deterministas en CUDA.
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                        deterministic=True, allow_tf32=False):
            return sum(model(windows, hours) for model in self.members) / len(self.members)


class WeatherEmbedding(nn.Module):
    window_size = 3
    modes = 48
    penalty = 0.05

    def __init__(self, harmonics):
        super().__init__()
        self.harmonics = harmonics
        features = self.modes * (1 + 2 * harmonics)
        for name, shape in {
            "grid": (1, *WRF_SHAPE[:2], 2),
            "x_clim": (24, *GFS_SHAPE),
            "y_clim": (24, *WRF_SHAPE),
            "scale": (4,),
            "projection": (math.prod(GFS_SHAPE), self.modes),
            "weights": (features, math.prod(WRF_SHAPE)),
        }.items():
            self.register_buffer(name, torch.zeros(shape))

    def features(self, anomaly, hours):
        modes = (anomaly / self.scale).flatten(1) @ self.projection
        features = [modes]
        for k in range(1, self.harmonics + 1):
            angle = (2 * math.pi * k / 24) * hours[:, None]
            features.extend((modes * angle.cos(), modes * angle.sin()))
        return torch.cat(features, dim=1)

    def base(self, anomaly, hours):
        fine = F.grid_sample(anomaly.permute(0, 3, 1, 2), self.grid.expand(len(hours), -1, -1, -1),
                             mode="bilinear", align_corners=True)
        return self.y_clim[hours] + fine.permute(0, 2, 3, 1)

    @torch.no_grad()
    def fit(self, block, static):
        device = self.grid.device
        x, y, h = (torch.as_tensor(a, device=device) for a in (block.x, block.y, block.hours))
        if (torch.bincount(h, minlength=24) == 0).any():
            raise ValueError("Se necesitan las 24 horas en el ajuste.")
        self.grid.copy_(torch.from_numpy(remap_grid(static)))
        for hour in range(24):
            self.x_clim[hour] = x[h == hour].double().mean(0)
            self.y_clim[hour] = y[h == hour].double().mean(0)
        anomaly = x - self.x_clim[h]
        self.scale.copy_(anomaly.square().mean((0, 1, 2)).sqrt().clamp_min(1e-6))
        design = (anomaly / self.scale).flatten(1).double()
        spectrum, vectors = torch.linalg.eigh(design.T @ design / len(h))
        self.projection.copy_(vectors[:, -self.modes:] / spectrum[-self.modes:].clamp_min(1e-8).sqrt())
        features = self.features(anomaly, h).double()
        gram = features.T @ features
        gram.diagonal().add_(len(h) * self.penalty)
        cross = torch.zeros_like(self.weights, dtype=torch.float64)
        for i in range(0, len(h), 64):
            batch = slice(i, i + 64)
            target = (y[batch] - self.base(anomaly[batch], h[batch])).flatten(1)
            cross += features[batch].T @ target.double()
        self.weights.copy_(torch.linalg.solve(gram, cross))
        return self

    def forward(self, windows, hours):
        anomaly = windows[:, -1] - self.x_clim[hours]
        correction = self.features(anomaly, hours) @ self.weights
        return self.base(anomaly, hours) + correction.reshape(-1, *WRF_SHAPE)

    def checkpoint(self):
        return {"architecture": "weather_embedding", "harmonics": self.harmonics,
                "state_dict": self.cpu().state_dict()}
