"""Modelo y preparación compartidos por entrenamiento e inferencia."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .windowing import window_indices


VARS = ("RH", "T", "U", "V")
GFS_SHAPE = (17, 13, 4)
WRF_SHAPE = (70, 35, 4)
BASES = ("clim", "corrected", "bilinear", "direct")
ARCHITECTURES = ("cnn", "residual_unet", "two_heads", "four_heads", "spatial_ridge")


def remap_grid(static):
    glat, glon, wlat, wlon = (
        np.asarray(static[key], dtype=np.float64)
        for key in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")
    )
    for axis, length, direction in (
        (glat, 17, -1), (glon, 13, 1), (wlat, 70, 1), (wlon, 35, 1)
    ):
        if axis.shape != (length,) or not np.isfinite(axis).all():
            raise ValueError("Eje geográfico inválido.")
        if not np.all(direction * np.diff(axis) > 0):
            raise ValueError("Orientación inesperada de un eje geográfico.")
    if not all(np.allclose(np.diff(axis), np.diff(axis)[0]) for axis in (glat, glon)):
        raise ValueError("El remapeo requiere ejes GFS regularmente espaciados.")
    y = 2 * (wlat - glat[0]) / (glat[-1] - glat[0]) - 1
    x = 2 * (wlon - glon[0]) / (glon[-1] - glon[0]) - 1
    if max(np.abs(y).max(), np.abs(x).max()) > 1:
        raise ValueError("La grilla WRF sale del dominio GFS.")
    gx, gy = np.meshgrid(x, y)
    return np.stack((gx, gy), axis=-1)[None].astype(np.float32)


def terrain_gradients(dem, latitudes, longitudes):
    """Derivadas de altura en m/m hacia el este y el norte en los centros WRF."""
    radius = 6_371_000.0
    lat = np.deg2rad(np.asarray(latitudes, dtype=np.float64))
    lon = np.deg2rad(np.asarray(longitudes, dtype=np.float64))
    north, east_at_equator = np.gradient(dem, radius * lat, radius * lon, edge_order=2)
    east = east_at_equator / np.cos(lat[:, None])
    return np.stack((east, north))


class DownscalingCNN(nn.Module):
    def __init__(self, width=32, base="corrected", zero_head=True, slopes=False, architecture="cnn",
                 upslope_wind=False, window_size=3):
        super().__init__()
        if width < 1 or base not in BASES:
            raise ValueError("Ancho o base de predicción inválidos.")
        self.width = width
        if window_size < 1:
            raise ValueError("La ventana debe contener al menos una hora.")
        self.window_size = window_size
        self.base = base
        self.slopes = slopes
        self.upslope_wind = upslope_wind
        if upslope_wind:
            self.register_buffer("terrain_gradient", torch.zeros(1, 2, *WRF_SHAPE[:2]))
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Arquitectura desconocida: {architecture}")
        self.architecture = architecture
        if architecture == "spatial_ridge":
            from proposals.spatial_ridge.model import SpatialRidge

            if base != "corrected":
                raise ValueError("spatial_ridge requiere la base de anomalías corrected.")
            self.ridge = SpatialRidge(WRF_SHAPE[:2])
        terrain_channels = 3 if slopes else 1
        self.encoder = nn.Sequential(
            nn.Conv2d(4 * window_size + 2, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        self.static_maps = nn.Parameter(torch.zeros(1, 8, *WRF_SHAPE[:2]))
        inputs = width + 8 + terrain_channels + int(upslope_wind)
        if architecture == "residual_unet":
            from proposals.residual_unet.model import ResidualUNetDecoder

            self.decoder = ResidualUNetDecoder(inputs, width)
            head = self.decoder.output
        elif architecture in ("two_heads", "four_heads"):
            from proposals.grouped_heads.model import grouped_decoder

            self.decoder = grouped_decoder(inputs, width, 2 if architecture == "two_heads" else 4)
            head = self.decoder[-1]
        else:
            self.decoder = nn.Sequential(
                nn.Conv2d(inputs, width, 3, padding=1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                nn.Conv2d(width, 4, 1),
            )
            head = self.decoder[-1]
        if zero_head:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        # Constantes persistentes de la grilla y del bloque de ajuste.
        for name, value in {
            "grid": torch.zeros(1, *WRF_SHAPE[:2], 2),
            "dem": torch.zeros(1, terrain_channels, *WRF_SHAPE[:2]),
            "x_mean": torch.zeros(4),
            "x_std": torch.ones(4),
            "x_clim": torch.zeros(24, *GFS_SHAPE),
            "y_clim": torch.zeros(24, *WRF_SHAPE),
            "y_scale": torch.ones(4),
            "y_mean": torch.zeros(4),
        }.items():
            self.register_buffer(name, value)

    @torch.no_grad()
    def set_preprocessing(self, static, x, y, hours):
        dem = np.asarray(static["dem"], dtype=np.float64)
        if dem.shape != WRF_SHAPE[:2] or not np.isfinite(dem).all() or dem.std() == 0:
            raise ValueError("DEM inválido o constante.")
        if not (np.bincount(hours, minlength=24) > 0).all():
            raise ValueError("El ajuste debe cubrir las 24 horas UTC.")
        x_clim = np.stack([x[hours == h].mean(axis=0, dtype=np.float64) for h in range(24)])
        y_clim = np.stack([y[hours == h].mean(axis=0, dtype=np.float64) for h in range(24)])
        y_scale = np.sqrt(np.asarray([
            np.square(y[hours == h] - y_clim[h]).sum(axis=(0, 1, 2))
            for h in range(24)
        ]).sum(axis=0) / (len(y) * np.prod(WRF_SHAPE[:2])))
        values = {
            "grid": remap_grid(static),
            "dem": ((dem - dem.mean()) / dem.std())[None, None],
            "x_mean": x.mean(axis=(0, 1, 2), dtype=np.float64),
            "x_std": x.std(axis=(0, 1, 2), dtype=np.float64),
            "x_clim": x_clim,
            "y_clim": y_clim,
            "y_scale": y_scale,
            "y_mean": np.average(
                y_clim.mean(axis=(1, 2)), axis=0, weights=np.bincount(hours, minlength=24)
            ),
        }
        if any(np.any(values[name] <= 0) for name in ("x_std", "y_scale")):
            raise ValueError("Escala de ajuste nula.")
        if self.slopes or self.upslope_wind:
            slopes = terrain_gradients(dem, static["wrf_lats"], static["wrf_lons"])
            if self.slopes:
                values["dem"] = np.concatenate((values["dem"], slopes[None]), axis=1)
            if self.upslope_wind:
                values["terrain_gradient"] = slopes[None]
        for name, value in values.items():
            buffer = getattr(self, name)
            buffer.copy_(torch.as_tensor(value, device=buffer.device, dtype=buffer.dtype))
        if self.architecture == "spatial_ridge":
            self.ridge.fit(x, y, hours, self)

    def remap(self, features):
        return F.grid_sample(
            features, self.grid.expand(len(features), -1, -1, -1),
            mode="bilinear", align_corners=True,
        )

    def remapped_anomaly(self, x, hours):
        anomaly = x - self.x_clim[hours]
        return self.remap(anomaly.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def reference(self, x, hours, base):
        if base == "clim":
            return self.y_clim[hours]
        if base == "direct":
            return self.y_mean.expand(len(x), *WRF_SHAPE)
        if base in ("corrected", "spatial_ridge"):
            anomaly = self.remapped_anomaly(x, hours)
            if base == "spatial_ridge":
                anomaly = self.ridge(anomaly)
            return self.y_clim[hours] + anomaly
        return self.remap(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def forward(self, windows, hours):
        batch = len(windows)
        x = (windows - self.x_mean) / self.x_std
        x = x.permute(0, 1, 4, 2, 3).reshape(batch, 4 * self.window_size, *GFS_SHAPE[:2])
        phase = 2 * torch.pi * hours.float() / 24
        time = torch.stack((phase.sin(), phase.cos()), dim=1)[..., None, None]
        time = time.expand(-1, -1, *GFS_SHAPE[:2])
        features = self.remap(self.encoder(torch.cat((x, time), dim=1)))
        terrain = self.dem.expand(batch, -1, -1, -1)
        maps = self.static_maps.expand(batch, -1, -1, -1)
        inputs = [features, terrain, maps]
        if self.upslope_wind:
            wind = self.remap(windows[:, -1, :, :, 2:].permute(0, 3, 1, 2))
            inputs.append((wind * self.terrain_gradient).sum(dim=1, keepdim=True))
        correction = self.decoder(torch.cat(inputs, dim=1))
        reference = self.reference(windows[:, -1], hours,
                                   "spatial_ridge" if self.architecture == "spatial_ridge" else self.base)
        return self.decode_correction(reference, correction.float().permute(0, 2, 3, 1))

    def decode_correction(self, reference, correction):
        return reference + self.y_scale * correction


@torch.inference_mode()
def predict_windows(model, windows, times, batch_size=32):
    if windows.shape != (len(times), model.window_size, *GFS_SHAPE) or len(times) == 0 or batch_size < 1:
        raise ValueError("Ventanas, tiempos o tamaño de lote inválidos.")
    _, hours = window_indices(times, k=1)
    device = model.grid.device
    model.eval()
    return np.concatenate([
        model(torch.as_tensor(windows[i:i + batch_size], device=device, dtype=torch.float32),
              torch.as_tensor(hours[i:i + batch_size], device=device)).cpu().numpy()
        for i in range(0, len(hours), batch_size)
    ])


def load_model(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_checkpoint(checkpoint).to(device).eval()


def model_from_checkpoint(checkpoint):
    if checkpoint.get("architecture") == "temporal_embedding":
        from proposals.temporal_embedding.model import TemporalEmbedding

        model = TemporalEmbedding()
        model.load_state_dict(checkpoint["state_dict"])
        return model
    if checkpoint.get("architecture") == "weather_average":
        from proposals.weather_embedding.model import WeatherAverage

        return WeatherAverage([model_from_checkpoint(member) for member in checkpoint["members"]])
    if checkpoint.get("architecture") == "weather_embedding":
        from proposals.weather_embedding.model import WeatherEmbedding

        model = WeatherEmbedding(checkpoint["harmonics"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
    model = DownscalingCNN(width=checkpoint["width"], base=checkpoint["base"],
                           slopes=checkpoint.get("slopes", False),
                           upslope_wind=checkpoint.get("upslope_wind", False),
                           window_size=checkpoint.get("window_size", 3),
                           architecture=checkpoint.get("architecture", "cnn"))
    model.load_state_dict(checkpoint["state_dict"])
    return model
