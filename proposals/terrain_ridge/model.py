"""Corrección local del modelo PCA con humedad y abrigo orográfico."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from app.downscaling import WRF_SHAPE
from proposals.weather_embedding.model import WeatherEmbedding


def directional_shelter(static, radius_m=15_000):
    """Máxima pendiente positiva hacia terreno a barlovento en ocho sectores."""
    latitudes = np.radians(np.asarray(static["wrf_lats"], dtype=float))
    longitudes = np.radians(np.asarray(static["wrf_lons"], dtype=float))
    dem = np.asarray(static["dem"])
    lat, lon = np.meshgrid(latitudes, longitudes, indexing="ij")
    output = np.zeros((8, *dem.shape), dtype=np.float32)
    for i, j in np.ndindex(dem.shape):
        north = 6_371_000 * (lat - lat[i, j])
        east = 6_371_000 * np.cos((lat + lat[i, j]) / 2) * (lon - lon[i, j])
        dist = np.hypot(north, east)
        inside = (dist > 0) & (dist <= radius_m)
        sector = np.floor(np.arctan2(north[inside], east[inside]) / (np.pi / 4) + 0.5).astype(int) % 8
        rises = (dem[inside] - dem[i, j]) / dist[inside]
        np.maximum.at(output[:, i, j], sector, rises)
    return output


def vapor_deficit(x):
    """kPa sobre agua líquida, con T en kelvin y RH en porcentaje."""
    temp = x[..., 1] - 273.15
    return 0.6108 * torch.exp(17.27 * temp / (temp + 237.3)) * (1 - x[..., 0] / 100)


class TerrainRidge(nn.Module):
    window_size = 3
    penalty = 0.25

    def __init__(self, vpd=False, shelter=False):
        super().__init__()
        self.embedding = WeatherEmbedding(0)
        self.vpd = vpd
        self.shelter = shelter
        shape = WRF_SHAPE[:2]
        features = 5 + int(vpd) + int(shelter)
        self.register_buffer("feature_clim", torch.zeros(24, *shape, features))
        self.register_buffer("local_weights", torch.zeros(*shape, features, 4))
        if shelter:
            self.register_buffer("barriers", torch.zeros(8, *shape))

    @property
    def grid(self):
        return self.embedding.grid

    def predictors(self, x):
        fields = x if not self.vpd else torch.cat((x, vapor_deficit(x)[..., None]), dim=-1)
        fine = F.grid_sample(fields.permute(0, 3, 1, 2), self.grid.expand(len(x), -1, -1, -1),
                             mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        u, v = fine[..., 2], fine[..., 3]
        speed = torch.hypot(u, v)
        parts = [fine, speed[..., None]]
        if self.shelter:
            # U/V apuntan a sotavento. Los sectores de abrigo apuntan hacia la fuente.
            sector = (torch.floor(torch.atan2(-v, -u) / (math.pi / 4) + 0.5).long() % 8)
            barrier = torch.gather(self.barriers, 0, sector)
            parts.append(torch.where(speed >= 1, barrier * speed, 0.)[..., None])
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def fit(self, block, static, embedding=None):
        if embedding is None:
            self.embedding.fit(block, static)
        else:
            self.embedding.load_state_dict(embedding.state_dict())
        device = self.grid.device
        if self.shelter:
            self.barriers.copy_(torch.from_numpy(directional_shelter(static)))
        x = torch.as_tensor(block.x, device=device)
        hours = torch.as_tensor(block.hours, device=device)
        for hour in range(24):
            self.feature_clim[hour] = self.predictors(x[hours == hour]).double().mean(0)
        n = self.local_weights.shape[-2]
        gram = torch.zeros(*WRF_SHAPE[:2], n, n, dtype=torch.float64, device=device)
        cross = torch.zeros_like(self.local_weights, dtype=torch.float64)
        for start in range(0, len(x), 64):
            rows = slice(start, start + 64)
            raw, h = x[rows], hours[rows]
            f = (self.predictors(raw) - self.feature_clim[h]).permute(1, 2, 0, 3).double()
            y = torch.as_tensor(block.y[rows], device=device)
            residual = (y - self.embedding(raw[:, None], h)).permute(1, 2, 0, 3).double()
            gram += f.mT @ f
            cross += f.mT @ residual
        scale = gram.mean((0, 1)).diagonal().clamp_min(1e-12)
        gram.diagonal(dim1=-2, dim2=-1).add_(self.penalty * scale)
        self.local_weights.copy_(torch.linalg.solve(gram, cross))
        return self

    def forward(self, windows, hours):
        features = self.predictors(windows[:, -1]) - self.feature_clim[hours]
        return self.embedding(windows, hours) + torch.einsum("bhwf,hwfc->bhwc", features, self.local_weights)

    def checkpoint(self):
        return {"architecture": "terrain_ridge", "vpd": self.vpd, "shelter": self.shelter,
                "state_dict": {k: v.cpu() for k, v in self.state_dict().items()}}
