"""Conjunto de la entrega: promedia los checkpoints de models/ con los pesos de conjunto.json.

conjunto.json es una lista de {"archivo": ..., "peso": ...}. Cada checkpoint guarda las horas
GFS que mira ("offsets", la ultima es la hora predicha) y, si usa la regresion global, sus
factores. proposals.global_ridge.model.load_model los reconstruye y delega en
app.downscaling los checkpoints de la CNN del equipo.

    from app.conjunto import predecir_conjunto
    Y = predecir_conjunto(X, times, "models")   # X: (horas, 17, 13, 4) -> Y: (horas, 70, 35, 4)
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[1]


def offset_indices(times, offsets):
    """Indices de las horas t+offset; si falta una hora se repite la propia, como en el entrenamiento."""
    fechas = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    posicion = {fecha: i for i, fecha in enumerate(fechas)}
    desfases = [timedelta(hours=int(o)) for o in offsets]
    return np.array([[posicion.get(fecha + d, i) for d in desfases] for i, fecha in enumerate(fechas)],
                    dtype=np.int64)


def cargar_conjunto(ruta, dispositivo="cpu"):
    """Lista de (modelo, peso) con los pesos normalizados para que sumen 1."""
    ruta = Path(ruta)
    archivo = ruta / "conjunto.json" if ruta.is_dir() else ruta
    miembros = json.loads(archivo.read_text(encoding="utf-8"))
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    from proposals.global_ridge.model import load_model

    modelos = [(load_model(archivo.parent / m["archivo"], dispositivo), float(m["peso"])) for m in miembros]
    total = sum(peso for _, peso in modelos)
    return [(modelo, peso / total) for modelo, peso in modelos]


@torch.inference_mode()
def predecir_conjunto(X, times, ruta, dispositivo="cpu", lote=64, modelos=None, inicio=0):
    """X: (horas, 17, 13, 4) GFS en unidades fisicas, fila 0 = norte; times en UTC (YYYYMMDDHH).

    Devuelve (horas, 70, 35, 4) con RH, T, U, V a 3 km, fila 0 = sur.
    """
    X = np.asarray(X, dtype=np.float32)
    horas = np.array([int(str(t)[8:10]) for t in times[inicio:]], dtype=np.int64)
    salida = 0
    for modelo, peso in modelos or cargar_conjunto(ruta, dispositivo):
        indices = offset_indices(times, getattr(modelo, "offsets", (-2, -1, 0)))[inicio:]
        partes = []
        for i in range(0, len(horas), lote):
            ventanas = torch.as_tensor(X[indices[i:i + lote]], device=dispositivo)
            partes.append(modelo(ventanas, torch.as_tensor(horas[i:i + lote], device=dispositivo))
                          .float().cpu().numpy())
        pred = np.concatenate(partes)
        pred[..., 0] = pred[..., 0].clip(0, 100)
        salida = salida + peso * pred
    return salida
