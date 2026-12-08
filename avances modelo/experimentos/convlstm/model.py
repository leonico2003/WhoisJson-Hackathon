"""Encoder recurrente de tres mapas GFS con memoria local por celda."""

import torch
from torch import nn


class ConvLSTMEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        # La proyección conserva el ancho y el decodificador de la CNN compacta.
        self.hidden = max(1, width // 2)
        self.gates = nn.Conv2d(4 + 2 + self.hidden, 4 * self.hidden, 3, padding=1)
        self.project = nn.Conv2d(self.hidden, width, 1)

    def forward(self, sequence, target_hour):
        batch, _, _, height, width = sequence.shape
        hidden = sequence.new_zeros(batch, self.hidden, height, width)
        cell = torch.zeros_like(hidden)
        for frame in sequence.unbind(dim=1):
            gates = self.gates(torch.cat((frame, target_hour, hidden), dim=1))
            update, forget, output, proposal = gates.chunk(4, dim=1)
            cell = forget.sigmoid() * cell + update.sigmoid() * proposal.tanh()
            hidden = output.sigmoid() * cell.tanh()
        return self.project(hidden)
