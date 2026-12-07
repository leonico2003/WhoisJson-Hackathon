"""Construye solo las filas que LightGBM ya seleccionó, en el orden del muestreo original."""
import numpy as np


def filas_muestreadas(construir, filas, datos):
    celdas = 70 * 35
    orden = np.argsort(filas)
    ordenadas = filas[orden]
    total_horas = len(datos[0])
    muestra = None
    base_rh = np.empty(len(filas), dtype=np.float32)
    for i in range(0, total_horas, 32):
        fin = min(total_horas, i + 32)
        inicio_sel, fin_sel = np.searchsorted(ordenadas, [i * celdas, fin * celdas])
        if inicio_sel == fin_sel:
            continue
        tabla, base = construir(np.arange(i, fin), *datos)
        destino = orden[inicio_sel:fin_sel]
        posiciones = ordenadas[inicio_sel:fin_sel] - i * celdas
        if muestra is None:
            muestra = np.empty((len(filas), tabla.shape[1]), dtype=tabla.dtype)
        muestra[destino] = tabla[posiciones]
        base_rh[destino] = base.reshape(-1, 4)[posiciones, 0]
    return muestra, base_rh
