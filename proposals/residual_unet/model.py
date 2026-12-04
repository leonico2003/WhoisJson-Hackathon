"""Decodificador espacial E02 sobre la grilla fina WRF."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualUNetDecoder(nn.Module):
    def __init__(self, input_channels, width):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(input_channels, width, 3, padding=1), nn.GELU())
        self.coarse = nn.Sequential(nn.Conv2d(width, 2 * width, 3, padding=1), nn.GELU())
        self.fusion = nn.Sequential(nn.Conv2d(3 * width, width, 3, padding=1), nn.GELU())
        self.output = nn.Conv2d(width, 4, 1)

    @staticmethod
    def resize(field, size):
        # Las dos resoluciones abarcan los mismos centros extremos, incluso con ancho impar.
        return F.interpolate(field, size=size, mode="bilinear", align_corners=True)

    def forward(self, inputs):
        fine = self.fine(inputs)
        height, width = fine.shape[-2:]
        coarse = self.coarse(self.resize(fine, (height // 2, width // 2)))
        context = self.resize(coarse, (height, width))
        return self.output(self.fusion(torch.cat((fine, context), dim=1)))
