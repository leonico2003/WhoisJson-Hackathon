"""Cabezas especializadas para RH/T y U/V, o una por variable."""

from torch import nn


def grouped_decoder(inputs, width, heads):
    if heads not in (2, 4) or width % heads:
        raise ValueError("El ancho debe ser divisible entre las dos o cuatro cabezas.")
    # Cada filtro oculto lee todo el tronco. La proyección agrupada conecta
    # cada bloque contiguo de filtros únicamente con sus variables de salida.
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1), nn.GELU(),
        nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        nn.Conv2d(width, 4, 1, groups=heads),
    )
