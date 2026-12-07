"""Script de alerta de heladas usando la mezcla 50/50 del producto.

Uso:
    .venv/bin/python app/ejemplo_producto.py
    .venv/bin/python app/ejemplo_producto.py --horas 48
    .venv/bin/python app/ejemplo_producto.py --desde 2026-07-01 --hasta 2026-07-02
"""
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
if not __package__:
    import sys
    sys.path.insert(0, str(RAIZ))
from app.predictor import DownscalingPredictor


def predecir_cnn(Xw, times, checkpoint, device="cpu"):
    """Punto de entrada para checkpoints individuales del entrenador CNN."""
    from app.downscaling import load_model, predict_windows
    from app.gfs_forecast import make_windows
    model = load_model(checkpoint, device)
    if Xw.ndim == 4:
        Xw, times = make_windows(Xw, times, k=model.window_size)
    return predict_windows(model, Xw, times)


def alerta_heladas(Y, times, umbral_c=0.0):
    T_c = Y[..., 1] - 273.15
    tmin = T_c.min(axis=0)
    hora_min = np.asarray(times)[T_c.argmin(axis=0)]
    helada = tmin < umbral_c
    return tmin, hora_min, helada


def a_hora_lima(t_utc):
    return (datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)).strftime("%a %d/%m %H:00")


def guardar_mapa(tmin, helada, dem, wrf_lats, wrf_lons, titulo, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = [wrf_lons.min(), wrf_lons.max(), wrf_lats.min(), wrf_lats.max()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 8), constrained_layout=True)
    im = ax[0].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm")
    ax[0].set_title("Temperatura mínima 3 km (°C)")
    fig.colorbar(im, ax=ax[0], shrink=0.7)
    ax[1].imshow(dem, origin="lower", extent=ext, cmap="gray")
    ax[1].contourf(
        np.linspace(ext[0], ext[1], tmin.shape[1]),
        np.linspace(ext[2], ext[3], tmin.shape[0]),
        helada.astype(float),
        levels=[0.5, 1.5],
        colors=["#4aa3ff"],
        alpha=0.6,
    )
    ax[1].set_title("Zonas con helada (<0 °C) sobre el relieve")
    for a in ax:
        a.set_xlabel("Longitud")
        a.set_ylabel("Latitud")
    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="AndesAlerta 3km · CLI alerta de heladas (modelo ganador Kaggle)")
    ap.add_argument("--horas", type=int, default=24, help="horas de pronóstico hacia adelante")
    ap.add_argument("--desde", help="fecha pasada YYYY-MM-DD (opcional)")
    ap.add_argument("--hasta", help="fecha pasada YYYY-MM-DD (opcional)")
    a = ap.parse_args()

    pred = DownscalingPredictor()
    out = pred.get_or_run_forecast(
        forecast_hours=a.horas,
        past_hours=6,
        cache_max_age_h=3.0,
        start_date=a.desde,
        end_date=a.hasta,
    )
    Y, times = out["Y"], out["times"]
    tmin, hora_min, helada = alerta_heladas(Y, times)

    os.makedirs(APP / "salidas", exist_ok=True)
    ruta = str(APP / "salidas" / "alerta_heladas.png")
    periodo = f"{a_hora_lima(times[0])} a {a_hora_lima(times[-1])} (hora de Lima)"
    guardar_mapa(tmin, helada, pred.dem, pred.wrf_lats, pred.wrf_lons, f"AndesAlerta 3km · {periodo}", ruta)

    print(f"Modelo: {pred.cfg['version']} ({pred.total_mb:.2f} MB) | dev={out['device']} | latencia={out['latency_s']:.2f}s")
    print(f"Periodo: {periodo}")
    print(f"Temperatura mínima en el dominio: {tmin.min():.1f} °C")
    print(f"Zonas con helada (<0 °C): {100 * helada.mean():.1f}% del territorio")
    if helada.any():
        i, j = np.unravel_index(tmin.argmin(), tmin.shape)
        print(
            f"Punto más frío: lat {pred.wrf_lats[i]:.2f}, lon {pred.wrf_lons[j]:.2f}, "
            f"{pred.dem[i, j]:.0f} m, {tmin[i, j]:.1f} °C el {a_hora_lima(hora_min[i, j])}"
        )
    print("Mapa guardado en", ruta)


if __name__ == "__main__":
    main()
