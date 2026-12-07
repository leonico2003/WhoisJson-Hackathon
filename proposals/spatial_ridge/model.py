"""Regresión de anomalías por celda WRF con contracción hacia un ajuste regional."""

import numpy as np
import torch
from torch import nn


class SpatialRidge(nn.Module):
    # Penalizaciones sobre errores medios y predictores de RMS unitaria.
    regional_penalty = 0.01
    local_penalty = 0.25

    def __init__(self, shape):
        super().__init__()
        self.register_buffer("weights", torch.zeros(*shape, 4, 4))

    @torch.no_grad()
    def fit(self, x, y, hours, model):
        """Acumula productos por celda en float64 usando solo horas del ajuste."""
        shape = self.weights.shape
        gram = np.zeros(shape, dtype=np.float64)
        cross = np.zeros_like(gram)
        for start in range(0, len(hours), 32):
            rows = slice(start, start + 32)
            h = torch.as_tensor(hours[rows], device=model.grid.device)
            current = torch.as_tensor(x[rows], dtype=model.grid.dtype, device=h.device)
            predictors = model.remapped_anomaly(current, h).cpu().double().numpy()
            targets = y[rows].astype(np.float64) - model.y_clim[h].cpu().numpy()
            # (lat, lon, variables, hora) @ (lat, lon, hora, variables)
            predictors = predictors.transpose(1, 2, 0, 3)
            transposed = predictors.swapaxes(-1, -2)
            gram += transposed @ predictors
            cross += transposed @ targets.transpose(1, 2, 0, 3)

        gram /= len(hours)
        cross /= len(hours)
        rms = np.sqrt(np.diag(gram.mean(axis=(0, 1))))
        rms = np.where(rms > 0, rms, 1.0)
        gram /= rms[:, None] * rms[None, :]
        cross /= rms[:, None]
        identity = np.eye(4)
        regional = np.linalg.solve(gram.mean(axis=(0, 1)) + self.regional_penalty * identity,
                                   cross.mean(axis=(0, 1)))
        local = np.linalg.solve(gram + self.local_penalty * identity,
                                cross + self.local_penalty * regional)
        self.weights.copy_(torch.as_tensor(local / rms[:, None]))

    def forward(self, anomaly):
        return torch.einsum("bhwi,hwio->bhwo", anomaly, self.weights)
