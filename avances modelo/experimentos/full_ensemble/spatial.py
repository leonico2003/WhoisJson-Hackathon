"""Ramas compactas sobre las grillas GFS y WRF del reto."""

import torch
from torch import nn
from torch.nn import functional as F


NAMES = ("mixture_of_experts", "cell_mlp", "wind_terrain", "convgru", "cnn3d",
         "transformer", "fourier_operator", "graph", "convcnp", "implicit_coordinates")


class ConvGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gates = nn.Conv2d(4 + width, 2 * width, 3, padding=1)
        self.proposal = nn.Conv2d(4 + width, width, 3, padding=1)
        self.width = width

    def forward(self, sequence):
        hidden = sequence.new_zeros(len(sequence), self.width, *sequence.shape[-2:])
        for frame in sequence.unbind(1):
            reset, update = self.gates(torch.cat((frame, hidden), 1)).sigmoid().chunk(2, 1)
            candidate = self.proposal(torch.cat((frame, reset * hidden), 1)).tanh()
            hidden = update * hidden + (1 - update) * candidate
        return hidden


class FourierLayer(nn.Module):
    def __init__(self, width, modes=4):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, width, width, modes, modes, 2) / width)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, x):
        frequency = torch.fft.rfft2(x)
        result = torch.zeros_like(frequency)
        modes = self.weight.shape[-2]
        for side, rows in enumerate((slice(0, modes), slice(-modes, None))):
            result[:, :, rows, :modes] = torch.einsum(
                "bixy,ioxy->boxy", frequency[:, :, rows, :modes], torch.view_as_complex(self.weight[side]))
        return F.gelu(self.local(x) + torch.fft.irfft2(result, s=x.shape[-2:]))


def geometry(grid):
    gy, gx = torch.meshgrid(torch.arange(17), torch.arange(13), indexing="ij")
    source = torch.stack((gx, gy), -1).float().reshape(-1, 2)
    target = (grid.cpu().reshape(-1, 2) + 1) * torch.tensor([6., 8.])
    dist = torch.cdist(target, source)
    neighbors = dist.topk(4, largest=False).indices
    offset = target[:, None] - source[neighbors]
    return neighbors, offset, dist


class SpatialMember(nn.Module):
    def __init__(self, name, grid, width=12):
        super().__init__()
        self.name = name
        self.register_buffer("grid", grid.detach().clone())
        self.lift = nn.Conv2d(12, width, 1) if name not in ("convgru", "cnn3d") else None
        if name == "convgru":
            self.operator = ConvGRU(width)
        elif name == "cnn3d":
            self.operator = nn.Conv3d(4, width, (3, 3, 3), padding=(0, 1, 1))
        elif name == "transformer":
            self.position = nn.Parameter(torch.zeros(1, 221, width))
            self.operator = nn.TransformerEncoderLayer(width, 3, width * 2, dropout=0., batch_first=True)
        elif name == "fourier_operator":
            self.operator = FourierLayer(width)
        elif name in ("graph", "implicit_coordinates", "convcnp"):
            neighbors, offset, dist = geometry(grid)
            if name == "convcnp":
                # Set convolution at query locations from encoded gridded context.
                self.context = nn.Conv2d(width, width, 3, padding=1)
                self.register_buffer("distance2", dist.square())
                self.log_length = nn.Parameter(torch.tensor(0.))
            else:
                self.register_buffer("neighbors", neighbors)
                self.register_buffer("offset", offset)
                self.message = nn.Sequential(nn.Linear(width + 2, width), nn.GELU(), nn.Linear(width, width))
                if name == "graph":
                    self.update = nn.Conv2d(width, width, 1)
        kernel = 3 if name in ("wind_terrain", "convgru", "cnn3d") else 1
        outputs = 12 if name == "mixture_of_experts" else (2 if name == "wind_terrain" else 4)
        self.head = nn.Sequential(nn.Conv2d(width + 5, width, kernel, padding=kernel // 2),
                                  nn.GELU(), nn.Conv2d(width, outputs, 1))
        if name == "mixture_of_experts":
            self.gate = nn.Conv2d(width + 5, 3, 1)

    def forward(self, sequence, terrain, clock):
        batch = len(sequence)
        if self.name == "convgru":
            hidden = self.operator(sequence)
        elif self.name == "cnn3d":
            hidden = F.gelu(self.operator(sequence.transpose(1, 2)).squeeze(2))
        else:
            hidden = self.lift(sequence.flatten(1, 2))
        if self.name == "fourier_operator":
            hidden = self.operator(hidden)
        if self.name == "transformer":
            tokens = hidden.flatten(2).transpose(1, 2) + self.position
            hidden = self.operator(tokens).transpose(1, 2).reshape_as(hidden)
        if self.name in ("graph", "implicit_coordinates"):
            # Graph messages aggregate four source neighbors. The implicit decoder
            # queries one local feature and its continuous offset at each WRF cell.
            k = 4 if self.name == "graph" else 1
            nodes = hidden.flatten(2).transpose(1, 2)[:, self.neighbors[:, :k]]
            offset = self.offset[:, :k].expand(batch, -1, -1, -1)
            messages = self.message(torch.cat((nodes, offset), -1))
            fine = messages.mean(2).transpose(1, 2).reshape(batch, -1, 70, 35)
            if self.name == "graph":
                fine = F.gelu(self.update(fine))
        elif self.name == "convcnp":
            weights = (-self.distance2 / (2 * self.log_length.exp().clamp(.2, 5).square())).softmax(1)
            fine = (self.context(hidden).flatten(2) @ weights.T).reshape(batch, -1, 70, 35)
        else:
            fine = F.grid_sample(hidden, self.grid.expand(batch, -1, -1, -1), align_corners=True)
        features = torch.cat((fine, terrain.expand(batch, -1, -1, -1),
                              clock[:, :, None, None].expand(-1, -1, 70, 35)), 1)
        result = self.head(features)
        if self.name == "mixture_of_experts":
            weights = self.gate(features).softmax(1).unsqueeze(2)
            result = (result.reshape(batch, 3, 4, 70, 35) * weights).sum(1)
        return result.permute(0, 2, 3, 1)
