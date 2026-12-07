"""Ventanas causales indexadas por hora válida UTC."""

from datetime import datetime, timedelta

import numpy as np


def window_indices(times, k=3):
    if k < 1:
        raise ValueError("La ventana debe contener al menos una hora.")
    dates = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    positions = {date: i for i, date in enumerate(dates)}
    if len(positions) != len(dates):
        raise ValueError("Hay timestamps UTC duplicados.")
    offsets = [timedelta(hours=lag) for lag in range(k - 1, -1, -1)]
    indices = np.array([
        [positions.get(date - offset, i) for offset in offsets]
        for i, date in enumerate(dates)
    ], dtype=np.int64).reshape(-1, k)
    hours = np.array([date.hour for date in dates], dtype=np.int64)
    return indices, hours
