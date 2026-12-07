"""Ridge sobre el estado GFS y los cambios observados en las últimas dos horas."""

import torch

from app.downscaling import WRF_SHAPE
from proposals.weather_embedding.model import WeatherEmbedding


class TemporalEmbedding(WeatherEmbedding):
    def __init__(self):
        super().__init__(harmonics=0)
        self.register_buffer("change_rms", torch.ones(2, self.modes))
        self.weights = torch.zeros(self.modes * 3, self.weights.shape[1])

    def changes(self, windows):
        # Orden de retardos: una hora, dos horas. El relleno oficial produce cero.
        difference = windows[:, -1:] - windows[:, :-1].flip(1)
        return (difference / self.scale).flatten(2) @ self.projection

    def window_features(self, windows, hours):
        anomaly = windows[:, -1] - self.x_clim[hours]
        current = self.features(anomaly, hours)
        changes = self.changes(windows) / self.change_rms
        return torch.cat((current, changes.flatten(1)), dim=1)

    @torch.no_grad()
    def fit(self, block, static):
        control = WeatherEmbedding(0).to(self.grid.device).fit(block, static)
        return self.fit_with_control(block, control)

    @torch.no_grad()
    def fit_with_control(self, block, control):
        # El control debe haberse ajustado sobre exactamente el mismo bloque.
        for name in ("grid", "scale", "projection", "x_clim", "y_clim"):
            getattr(self, name).copy_(getattr(control, name))
        device = self.grid.device
        x = torch.as_tensor(block.x, device=device)
        hours = torch.as_tensor(block.hours, device=device)
        indices = torch.as_tensor(block.indices, device=device)
        windows = x[indices]
        self.change_rms.copy_(self.changes(windows).square().mean(0).sqrt().clamp_min(1e-6))
        features = self.window_features(windows, hours).double()
        gram = features.T @ features
        gram.diagonal().add_(len(hours) * self.penalty)
        cross = torch.zeros_like(self.weights, dtype=torch.float64)
        for i in range(0, len(hours), 64):
            batch = slice(i, i + 64)
            h = hours[batch]
            base = self.base(x[batch] - self.x_clim[h], h)
            target = torch.as_tensor(block.y[batch], device=device) - base
            cross += features[batch].T @ target.flatten(1).double()
        self.weights.copy_(torch.linalg.solve(gram, cross))
        return self

    def forward(self, windows, hours):
        base = self.base(windows[:, -1] - self.x_clim[hours], hours)
        correction = self.window_features(windows, hours) @ self.weights
        return base + correction.reshape(-1, *WRF_SHAPE)

    def checkpoint(self):
        return {"architecture": "temporal_embedding",
                "state_dict": {key: value.cpu() for key, value in self.state_dict().items()}}
