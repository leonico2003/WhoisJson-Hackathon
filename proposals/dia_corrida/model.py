"""Red por dia de corrida: el WRF arranca cada dia a las 00 UTC, asi que cada hora depende del GFS de todo el dia.

GlobalCNN apila las horas de la ventana como canales, y con ventanas largas la primera capa crece con la ventana
y sobreajusta (~120 dias de ajuste). Aqui una misma capa codifica cada hora GFS por separado, con la hora UTC del
cuadro y su distancia a la hora predicha, y una mezcla aprendida por canal suma los cuadros. La mezcla empieza con
todo el peso en la hora predicha, asi que al inicio es la red de una sola hora y el resto del dia entra solo si
ayuda. Los offsets >= 100 son horas fijas del mismo dia (100 = 00 UTC), como en offset_indices de gpu_sweep.
"""
import torch
from torch import nn

from app.downscaling import GFS_SHAPE
from proposals.global_ridge.model import GlobalCNN


class DayCNN(GlobalCNN):
    """profundo: cada cuadro pasa por conv + GELU + conv antes de mezclarse; sin eso, cuadro y mezcla son una
    sola capa lineal sobre todo el dia."""

    def __init__(self, width=192, offsets=(-1, 1, 0), profundo=False):
        super().__init__(width, window_size=1)
        self.architecture = "day_cnn"
        self.offsets = tuple(offsets)
        self.window_size = len(self.offsets)
        # Cuadro: 4 variables + seno/coseno de su hora UTC + distancia a la hora predicha (/12 h).
        self.frame = nn.Conv2d(7, width, 3, padding=1)
        if profundo:
            self.frame = nn.Sequential(self.frame, nn.GELU(), nn.Conv2d(width, width, 1))
        mix = torch.zeros(len(self.offsets), width)
        mix[-1] = 1.0
        self.mix = nn.Parameter(mix)
        # Despues de mezclar: segunda capa del codificador con la fase de la hora predicha.
        self.encoder = nn.Sequential(nn.GELU(), nn.Conv2d(width + 2, width, 3, padding=1), nn.GELU())
        self.register_buffer("offset_t", torch.as_tensor(self.offsets, dtype=torch.long))

    def frame_hours(self, hours):
        fixed = self.offset_t >= 100
        relative = (hours[:, None] + self.offset_t[None]) % 24
        absolute = (self.offset_t - 100).expand_as(relative)
        frame = torch.where(fixed[None], absolute, relative)
        lead = torch.where(fixed[None], frame - hours[:, None], self.offset_t[None].expand_as(relative))
        return frame, lead

    def encode(self, windows, hours):
        batch, frames = windows.shape[:2]
        x = (windows - self.x_mean) / self.x_std
        x = x.permute(0, 1, 4, 2, 3)
        frame, lead = self.frame_hours(hours)
        phase = 2 * torch.pi * frame.float() / 24
        extra = torch.stack((phase.sin(), phase.cos(), lead.float() / 12), dim=2)
        extra = extra[..., None, None].expand(-1, -1, -1, *GFS_SHAPE[:2])
        h = self.frame(torch.cat((x, extra), dim=2).flatten(0, 1)).view(batch, frames, -1, *GFS_SHAPE[:2])
        h = torch.einsum("bfchw,fc->bchw", h, self.mix)
        target = 2 * torch.pi * hours.float() / 24
        cycle = torch.stack((target.sin(), target.cos()), dim=1)
        time = cycle[..., None, None].expand(-1, -1, *GFS_SHAPE[:2])
        return self.encoder(torch.cat((h, time), dim=1)), cycle

    def forward(self, windows, hours):
        batch = len(windows)
        features, cycle = self.encode(windows, hours)
        features = self.remap(features)
        inputs = torch.cat((features, self.dem.expand(batch, -1, -1, -1),
                            self.static_maps.expand(batch, -1, -1, -1)), dim=1)
        hidden = self.decoder[:-1](inputs)
        z = ((windows[:, -1] - self.x_clim[hours]) / self.g_scale).flatten(1) @ self.g_proj
        gamma, beta = torch.tanh(self.film(torch.cat((z.clamp(-5, 5), cycle), dim=1))).chunk(2, dim=1)
        hidden = hidden * (1 + gamma[..., None, None]) + beta[..., None, None]
        correction = self.decoder[-1](hidden)
        reference = self.reference(windows[:, -1], hours, "corrected")
        return reference + self.y_scale * correction.float().permute(0, 2, 3, 1)


class DayGlobalCNN(GlobalCNN):
    """GlobalCNN con su ventana corta apilada como canales, mas el dia de corrida codificado cuadro por cuadro.

    offsets: primero las horas fijas del dia (>= 100), despues la ventana relativa que termina en 0. La mezcla
    de los cuadros del dia empieza en cero, asi que al inicio es exactamente GlobalCNN con su ventana corta.
    """

    def __init__(self, width=192, offsets=(100, -1, 1, 0)):
        offsets = tuple(offsets)
        day = tuple(o for o in offsets if o >= 100)
        near = tuple(o for o in offsets if o < 100)
        if offsets != day + near or near[-1] != 0:
            raise ValueError("Primero las horas fijas del dia y al final la ventana relativa que termina en 0.")
        super().__init__(width, window_size=len(near))
        self.architecture = "day_global_cnn"
        self.offsets, self.n_day = offsets, len(day)
        self.frame = nn.Conv2d(7, width, 3, padding=1)
        self.mix = nn.Parameter(torch.zeros(len(day), width))
        self.register_buffer("day_hours", torch.as_tensor([o - 100 for o in day], dtype=torch.long))

    def forward(self, windows, hours):
        batch = len(windows)
        days, near = windows[:, :self.n_day], windows[:, self.n_day:]
        x = (near - self.x_mean) / self.x_std
        x = x.permute(0, 1, 4, 2, 3).reshape(batch, 4 * self.window_size, *GFS_SHAPE[:2])
        phase = 2 * torch.pi * hours.float() / 24
        cycle = torch.stack((phase.sin(), phase.cos()), dim=1)
        time = cycle[..., None, None].expand(-1, -1, *GFS_SHAPE[:2])
        h = self.encoder[0](torch.cat((x, time), dim=1))
        d = ((days - self.x_mean) / self.x_std).permute(0, 1, 4, 2, 3)
        frame_phase = 2 * torch.pi * self.day_hours.float() / 24
        lead = (self.day_hours[None] - hours[:, None]).float() / 12
        extra = torch.stack((frame_phase.sin().expand_as(lead), frame_phase.cos().expand_as(lead), lead), dim=2)
        extra = extra[..., None, None].expand(-1, -1, -1, *GFS_SHAPE[:2])
        f = self.frame(torch.cat((d, extra), dim=2).flatten(0, 1)).view(batch, self.n_day, -1, *GFS_SHAPE[:2])
        h = h + torch.einsum("bfchw,fc->bchw", f, self.mix)
        features = self.remap(self.encoder[1:](h))
        inputs = torch.cat((features, self.dem.expand(batch, -1, -1, -1),
                            self.static_maps.expand(batch, -1, -1, -1)), dim=1)
        hidden = self.decoder[:-1](inputs)
        z = ((windows[:, -1] - self.x_clim[hours]) / self.g_scale).flatten(1) @ self.g_proj
        gamma, beta = torch.tanh(self.film(torch.cat((z.clamp(-5, 5), cycle), dim=1))).chunk(2, dim=1)
        hidden = hidden * (1 + gamma[..., None, None]) + beta[..., None, None]
        correction = self.decoder[-1](hidden)
        reference = self.reference(windows[:, -1], hours, "corrected")
        return reference + self.y_scale * correction.float().permute(0, 2, 3, 1)
