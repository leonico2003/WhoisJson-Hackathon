"""Cola de experimentos para mejorar el modelo. Desde la raiz del repositorio, con la GPU:

    python -m proposals.gpu_sweep.exp

Entrena cada configuracion en 4 cortes y 3 semillas y guarda los resultados tras cada una.
Despues elige el mejor conjunto solo con la validacion, lo entrena con todo el
entrenamiento (8 semillas) y escribe submission.zip. Tarda alrededor de una hora.

Segunda y tercera tanda, sumando sus resultados a los de la primera corrida:

    python -m proposals.gpu_sweep.exp --resume runs/gpu_sweep/exp-1206-095628 --segunda
    python -m proposals.gpu_sweep.exp --resume runs/gpu_sweep/exp-1206-095628 --tercera

Cortes (las estadisticas y la regresion global salen solo del bloque de ajuste):
    A  ajuste < 16 may, valida 16 may - 30 jun (45 dias)
    B  ajuste < 1 jun,  valida 1 - 30 jun
    C  ajuste < 16 jun, valida 16 - 30 jun
    S  ajuste con el 70 % de dias mas humedos segun el GFS, valida con el 30 % mas seco

"total" es la media de A, B, C y S y es lo que decide. "3 bloques" se compara con la tabla
anterior (16-31 may con A, 1-15 jun con B, 16-30 jun con C). Cada entrenamiento se evalua
con sus pesos finales (raw) y con su promedio exponencial (ema). test.npz solo se usa en el
paso final para predecir. Si se corta, se continua con --resume runs/gpu_sweep/exp-...
"""
import argparse
import copy
import json
import random
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.downscaling import GFS_SHAPE, WRF_SHAPE, DownscalingCNN
from app.windowing import window_indices
from proposals.global_ridge.model import (DeepCNN, GlobalCNN, RidgeCNN, RidgeHourCNN, apply_hourly_wind,
                                          checkpoint, fit_global_ridge, fit_hourly_wind, round_to_half)
from train.cnn import Block, read_training, submission_frame

REPO = Path(__file__).resolve().parents[2]
OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])
EMA_DECAY = 0.995
FOLDS = ("A", "B", "C", "S", "H1", "H2")
# Configuraciones sin entrenamiento por gradiente: regresion global, con climatologia reciente
# y con la correccion horaria del viento.
RIDGES = ("ridge", "ridge_t", "ridge_th")


def spec(base, arch, width, epochs, schedule, ridge_input=False, lr=2e-3, wd=1e-4, offsets=(-2, -1, 0),
         trail=0, recency=0, loss="mse", noise=0.0):
    # offsets: horas GFS relativas que ve la red; la ultima siempre es la hora que se predice.
    # trail: si es > 0, la base usa el sesgo WRF - GFS de los ultimos `trail` dias disponibles.
    # recency: si es > 0, cada hora se muestrea con peso exp(-dias antes del fin del ajuste / recency).
    # noise: desvio del ruido gaussiano sumado a las entradas al entrenar, en unidades del desvio de cada variable.
    # loss: "mse" (error cuadratico escalado) o "metrica" (media por variable de la raiz del error cuadratico
    # sobre la constante oficial, como el score).
    return {"base": base, "arch": arch, "width": width, "epochs": epochs, "schedule": schedule,
            "ridge_input": ridge_input, "lr": lr, "wd": wd, "offsets": tuple(offsets), "trail": trail,
            "recency": recency, "loss": loss, "noise": noise}


def uses_ridge(config):
    return config["base"] == "ridge" or config["ridge_input"]


# En orden de prioridad: si la noche se corta, lo primero ya responde lo importante.
CONFIGS = {
    "cnn": spec("corrected", "cnn", 32, 18, 25),            # receta actual del equipo
    "r_cnn": spec("ridge", "cnn", 32, 18, 25),              # misma red sobre la base global
    "r_cnn25": spec("ridge", "cnn", 32, 25, 25),            # + ciclo completo de aprendizaje
    "ri_cnn": spec("ridge", "cnn", 32, 25, 25, True),       # + la red ve la base global
    "r_unet": spec("ridge", "residual_unet", 32, 25, 25),
    "r_cnn64": spec("ridge", "cnn", 64, 25, 25),
    "unet": spec("corrected", "residual_unet", 32, 18, 25),
    "cnn64": spec("corrected", "cnn", 64, 18, 25),
    "r_cnn50": spec("ridge", "cnn", 32, 50, 50),
    "ri_unet": spec("ridge", "residual_unet", 32, 25, 25, True),
    "ri_cnn64": spec("ridge", "cnn", 64, 25, 25, True),
    "r_unet64": spec("ridge", "residual_unet", 64, 25, 25),
    # Segunda tanda: base corrected (la mejor), mas capacidad, mas contexto y regularizacion.
    "dunet32": spec("corrected", "deep_unet", 32, 25, 25, lr=1e-3),          # U-Net de 4 niveles
    "rc_cnn64": spec("corrected", "cnn", 64, 18, 25, ridge_input=True),      # ve la regresion global
    "cnn96": spec("corrected", "cnn", 96, 18, 25),
    "cnn64c": spec("corrected", "cnn", 64, 18, 25, offsets=(-1, 1, 0)),     # horas t-1, t+1 y t
    "cnn64wd": spec("corrected", "cnn", 64, 18, 25, wd=0.05),
    "unet64": spec("corrected", "residual_unet", 64, 18, 25),
    "rc_dunet32": spec("corrected", "deep_unet", 32, 25, 25, lr=1e-3, ridge_input=True),
    "cnn128": spec("corrected", "cnn", 128, 18, 25),
    "dunet16": spec("corrected", "deep_unet", 16, 25, 25, lr=1e-3),
}
SECOND_ROUND = ["dunet32", "rc_cnn64", "cnn96", "cnn64c", "cnn64wd", "unet64", "rc_dunet32", "cnn128", "dunet16"]
# Tercera tanda: base con el sesgo de los ultimos 30 dias. En entrenamiento ese sesgo se toma con un
# desfase al azar de 2 a 35 dias, como el que hay entre el fin del entrenamiento y cada dia de test.
CONFIGS.update({
    "t_cnn64": spec("corrected", "cnn", 64, 18, 25, trail=30),
    "t_cnn": spec("corrected", "cnn", 32, 18, 25, trail=30),
    "t_unet": spec("corrected", "residual_unet", 32, 18, 25, trail=30),
    "t_cnn64_45": spec("corrected", "cnn", 64, 18, 25, trail=45),
    "t_cnn96": spec("corrected", "cnn", 96, 18, 25, trail=30),
    "t_cnn128": spec("corrected", "cnn", 128, 18, 25, trail=30),
    "t_cnn160": spec("corrected", "cnn", 160, 18, 25, trail=30),
})
# En la CNN la base reciente empeoro (cortes A y C, semilla 0): la red ya aprende la deriva del
# sesgo a partir del estado del GFS y sumarle el sesgo reciente la cuenta dos veces. Solo la
# regresion global (ridge_t) gana con ella, asi que la tercera tanda sigue la pista del ancho.
CONFIGS.update({
    "unet96": spec("corrected", "residual_unet", 96, 18, 25),
    "cnn160": spec("corrected", "cnn", 160, 18, 25),
    "unet128": spec("corrected", "residual_unet", 128, 18, 25),
    "cnn192": spec("corrected", "cnn", 192, 18, 25),
})
THIRD_ROUND = ["ridge_t", "cnn160", "unet96", "cnn192", "unet128"]
# Cuarta tanda (revision externa): rama global condicionada por la hora y correccion horaria de U/V.
CONFIGS.update({
    "gcnn96": spec("corrected", "global_cnn", 96, 18, 25),
    "gcnn192": spec("corrected", "global_cnn", 192, 18, 25),
})
FOURTH_ROUND = ["ridge_th", "gcnn96", "gcnn192"]
# Quinta tanda: horas GFS de t-3 a t+3. El test trae las 792 horas y la regresion global mejora las cuatro
# variables con esa ventana (harness/analisis/EDA.md). La hora que se predice va al final.
W7 = (-3, -2, -1, 1, 2, 3, 0)
W5 = (-2, -1, 1, 2, 0)
CONFIGS.update({
    "gcnn192_w7": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7),
    "cnn192_w7": spec("corrected", "cnn", 192, 18, 25, offsets=W7),
    "gcnn192_w5": spec("corrected", "global_cnn", 192, 18, 25, offsets=W5),
})
FIFTH_ROUND = ["gcnn192", "gcnn192_w7", "cnn192", "cnn192_w7", "gcnn192_w5"]
# Sexta tanda: muestreo con mas peso en las semanas recientes (el test es la estacion seca que sigue a junio).
CONFIGS.update({
    "gcnn192_w7_r30": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, recency=30),
    "gcnn192_w7_r60": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, recency=60),
    "cnn192_w7_r45": spec("corrected", "cnn", 192, 18, 25, offsets=W7, recency=45),
})
SIXTH_ROUND = ["gcnn192_w7_r30", "gcnn192_w7_r60", "cnn192_w7_r45"]
# Septima tanda: arquitecturas con otro sesgo inductivo y la ventana nueva, para diversidad del conjunto.
CONFIGS.update({
    "unet96_w7": spec("corrected", "residual_unet", 96, 18, 25, offsets=W7),
    "dunet32_w7": spec("corrected", "deep_unet", 32, 25, 25, lr=1e-3, offsets=W7),
    "gcnn256_w7": spec("corrected", "global_cnn", 256, 18, 25, offsets=W7),
})
SEVENTH_ROUND = ["ridge_th", "unet96_w7", "dunet32_w7", "gcnn256_w7"]
# Mejor punto de la búsqueda con Optuna (cortes B y C): más ancha, menos épocas, lr y wd más bajos, y el
# ciclo de lr completo dentro de las épocas.
CONFIGS.update({
    "gcnn256_opt": spec("corrected", "global_cnn", 256, 14, 14, lr=1.1e-3, wd=2e-5, offsets=W7),
    "gcnn320_opt": spec("corrected", "global_cnn", 320, 13, 13, lr=1e-3, wd=1.1e-6, offsets=W7),
    "gcnn384_opt": spec("corrected", "global_cnn", 384, 13, 13, lr=1.1e-3, wd=6e-5, offsets=W7),
    # Misma lección llevada a la red sin rama global, para diversidad en el conjunto.
    "cnn320_opt": spec("corrected", "cnn", 320, 13, 13, lr=1e-3, wd=1.1e-6, offsets=W7),
})
EIGHTH_ROUND = ["gcnn320_opt", "gcnn384_opt", "cnn320_opt"]
# El error crece desde ~0,16 a las 00 UTC hasta ~0,9 a las 21 UTC (viento): la corrida diaria evoluciona por
# su cuenta desde el arranque. Se agrega el GFS de la hora de arranque, o de las 8 horas sinopticas del dia.
DIA = (100, 103, 106, 109, 112, 115, 118, 121)
CONFIGS.update({
    "gcnn192_w7_ini": spec("corrected", "global_cnn", 192, 18, 25, offsets=(100,) + W7),
    "gcnn192_w7_dia": spec("corrected", "global_cnn", 192, 18, 25, offsets=DIA + W7),
})
NINTH_ROUND = ["gcnn192_w7_ini", "gcnn192_w7_dia"]
# Ventanas deslizantes mas largas (sin rasgos constantes por dia, que dejan memorizar cada dia).
W13 = tuple(o for o in range(-6, 7) if o) + (0,)
W25 = tuple(o for o in range(-12, 13) if o) + (0,)
W13S = (-6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 0)
CONFIGS.update({
    "gcnn192_w13": spec("corrected", "global_cnn", 192, 18, 25, offsets=W13),
    "gcnn192_w25": spec("corrected", "global_cnn", 192, 18, 25, offsets=W25),
    "cnn192_w13": spec("corrected", "cnn", 192, 18, 25, offsets=W13),
})
# Las entradas extra sobreajustan (~120 dias): se prueba regularizar con ruido en las entradas.
CONFIGS.update({
    "gcnn192_w7_n05": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, noise=0.05),
    "gcnn192_w7_n15": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, noise=0.15),
    "cnn192_w7_n10": spec("corrected", "cnn", 192, 18, 25, offsets=W7, noise=0.10),
    "gcnn192_w7_n25": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, noise=0.25),
    "gcnn192_w7_n40": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, noise=0.40),
    "cnn192_w7_n25": spec("corrected", "cnn", 192, 18, 25, offsets=W7, noise=0.25),
    "gcnn192_w13_n25": spec("corrected", "global_cnn", 192, 18, 25, offsets=W13, noise=0.25),
    # 0.25 y 0.40 empeoran; se lleva 0.10-0.15 al resto de miembros del conjunto.
    "gcnn192_n15": spec("corrected", "global_cnn", 192, 18, 25, noise=0.15),
    "gcnn192_w5_n15": spec("corrected", "global_cnn", 192, 18, 25, offsets=W5, noise=0.15),
    "cnn192_w7_n15": spec("corrected", "cnn", 192, 18, 25, offsets=W7, noise=0.15),
})
# Red por dia de corrida: un codificador compartido por hora GFS y una mezcla aprendida de los cuadros.
DIA24 = tuple(100 + h for h in range(24))
DIA3 = tuple(100 + h for h in range(0, 24, 3))
CONFIGS.update({
    "dcnn192_w7_n15": spec("corrected", "day_cnn", 192, 18, 25, offsets=W7, noise=0.15),
    "dcnn192_d3_n15": spec("corrected", "day_cnn", 192, 18, 25, offsets=DIA3 + W7, noise=0.15),
    "dcnn192_d24_n15": spec("corrected", "day_cnn", 192, 18, 25, offsets=DIA24 + W7, noise=0.15),
    # El dia completo suma +0,008 dentro de day_cnn; el hibrido conserva la ventana apilada de gcnn192_w7.
    "hgcnn192_d24_n15": spec("corrected", "day_global_cnn", 192, 18, 25, offsets=DIA24 + W7, noise=0.15),
    "dcnn256_d24_n15": spec("corrected", "day_cnn", 256, 18, 25, offsets=DIA24 + W7, noise=0.15),
    "dcnn192_d24_n25": spec("corrected", "day_cnn", 192, 18, 25, offsets=DIA24 + W7, noise=0.25),
    # 256 gana a 192 en los cuatro cortes: se sigue subiendo el ancho.
    "dcnn320_d24_n15": spec("corrected", "day_cnn", 320, 18, 25, offsets=DIA24 + W7, noise=0.15),
    "hgcnn256_d24_n15": spec("corrected", "day_global_cnn", 256, 18, 25, offsets=DIA24 + W7, noise=0.15),
    "dcnn256_d24_n15_e25": spec("corrected", "day_cnn", 256, 25, 25, offsets=DIA24 + W7, noise=0.15),
    "dcnn256_d24p_n15": {**spec("corrected", "day_cnn", 256, 18, 25, offsets=DIA24 + W7, noise=0.15), "profundo": True},
})
CONFIGS.update({
    "gcnn192_w7_met": spec("corrected", "global_cnn", 192, 18, 25, offsets=W7, loss="metrica"),
    "cnn192_w7_met": spec("corrected", "cnn", 192, 18, 25, offsets=W7, loss="metrica"),
})
RIDGE_TRAIL = 30

LOG = None


def log(message="", end="\n"):
    print(message, end=end, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as handle:
            handle.write(message + end)


def offset_indices(times, offsets):
    """Indices de las horas t+offset; si falta una hora se repite la propia (como window_indices).

    Un offset >= 100 es una hora fija del mismo dia (100 = 00 UTC, 121 = 21 UTC): el WRF arranca cada dia a
    las 00 UTC, asi que el estado de arranque y el resto del dia de GFS describen la corrida completa.
    """
    dates = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    position = {date: i for i, date in enumerate(dates)}

    def target(date, o):
        return date.replace(hour=o - 100) if o >= 100 else date + timedelta(hours=o)

    return np.array([[position.get(target(date, o), i) for o in offsets]
                     for i, date in enumerate(dates)], dtype=np.int64)


class Series:
    """Serie horaria completa en el dispositivo; las ventanas usan todas las horas de entrada."""

    def __init__(self, x, times, device, y=None):
        self.x, self.times, self.y, self.device = x, times, y, device
        self.windows, self.hours = window_indices(times)
        self.x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.windows_t = torch.as_tensor(self.windows, device=device)
        self.hours_t = torch.as_tensor(self.hours, device=device)
        self.y_t = None if y is None else torch.as_tensor(y, dtype=torch.float32, device=device)
        self.cache = {(-2, -1, 0): self.windows_t}
        self.day = np.array([datetime.strptime(str(t)[:8], "%Y%m%d").toordinal() for t in times])
        self.day_t = torch.as_tensor(self.day, device=device)

    def window(self, offsets):
        offsets = tuple(offsets)
        if offsets not in self.cache:
            self.cache[offsets] = torch.as_tensor(offset_indices(self.times, offsets), device=self.device)
        return self.cache[offsets]


class Trailing:
    """Sumas acumuladas por dia y hora del ajuste: medias de ventanas de dias sin mirar el futuro."""

    def __init__(self, data, static, rows):
        device = data.device
        self.first = int(data.day[rows].min())
        days = data.day[rows] - self.first
        self.days = int(days.max()) + 1
        helper = DownscalingCNN(8, "corrected", True)
        helper.set_preprocessing(static, data.x[rows], data.y[rows], data.hours[rows])
        self.helper = helper.to(device)
        n_out, n_in = int(np.prod(WRF_SHAPE)), int(np.prod(GFS_SHAPE))
        sums_r = torch.zeros(self.days * 24, n_out, device=device)
        sums_x = torch.zeros(self.days * 24, n_in, device=device)
        counts = torch.zeros(self.days * 24, device=device)
        index = torch.as_tensor(days * 24 + data.hours[rows], device=device)
        for part, idx in zip(torch.as_tensor(rows, device=device).split(256), index.split(256)):
            x = data.x_t[part]
            with torch.no_grad():
                resid = data.y_t[part] - self.remap(x)
            sums_r.index_add_(0, idx, resid.reshape(len(part), -1))
            sums_x.index_add_(0, idx, x.reshape(len(part), -1))
            counts.index_add_(0, idx, torch.ones(len(part), device=device))

        def cumulative(t):
            t = t.view(self.days, 24, *t.shape[1:])
            return torch.cat((torch.zeros_like(t[:1]), t.cumsum(0)))

        self.cum_r, self.cum_x, self.cum_c = cumulative(sums_r), cumulative(sums_x), cumulative(counts)

    @torch.no_grad()
    def remap(self, x):
        return self.helper.remap(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def window(self, days, hours, gaps, length):
        """Sesgo WRF - remap(GFS) y GFS medio de los `length` dias que terminan `gaps` dias antes."""
        days = days - self.first
        hi = (days - gaps + 1).clamp(0, self.days)
        lo = (days - gaps - length + 1).clamp(0, self.days)
        count = self.cum_c[hi, hours] - self.cum_c[lo, hours]
        resid = self.cum_r[hi, hours] - self.cum_r[lo, hours]
        x = self.cum_x[hi, hours] - self.cum_x[lo, hours]
        short = count < min(7, length)
        if short.any():
            # Al comienzo de la serie no hay historia: se usan los primeros `length` dias.
            first = min(length, self.days)
            count = torch.where(short, self.cum_c[first, hours] - self.cum_c[0, hours], count)
            resid = torch.where(short[:, None], self.cum_r[first, hours] - self.cum_r[0, hours], resid)
            x = torch.where(short[:, None], self.cum_x[first, hours] - self.cum_x[0, hours], x)
        count = count.clamp(min=1)[:, None]
        return (resid / count).view(-1, *WRF_SHAPE), (x / count).view(-1, *GFS_SHAPE)

    def after(self, length):
        """Lo mismo para los ultimos `length` dias del ajuste, por hora: lo que se usa en test."""
        hours = torch.arange(24, device=self.cum_c.device)
        days = torch.full((24,), self.first + self.days - 1, device=hours.device)
        return self.window(days, hours, torch.zeros_like(hours), length)

    def gaps(self, days):
        """Desfase de validacion: dias despues del fin del ajuste; si es intercalado, 2 a 35 dias."""
        last = self.first + self.days - 1
        return torch.where(days > last, days - last, 2 + days % 34)


def make_folds(x, times):
    def between(start, end):
        return (times >= start) & (times < end)

    day = np.array([t[:8] for t in times])
    rh = x[..., 0].mean(axis=(1, 2))
    daily = {d: rh[day == d].mean() for d in np.unique(day)}
    day_rh = np.array([daily[d] for d in day])
    dry = day_rh < np.quantile(day_rh, 0.30)
    may = between("2024051600", "2024060100")
    jun1 = between("2024060100", "2024061600")
    jun2 = between("2024061600", "2024070100")
    def hindcast(origin):
        # Ajuste hasta el dia de origen inclusive; se valida de +2 a +35 dias, como el test.
        days = np.array([f"{t[:4]}-{t[4:6]}-{t[6:8]}" for t in times], dtype="datetime64[D]")
        lead = (days - np.datetime64(origin)).astype(int)
        return lead <= 0, {"+2-15": (lead >= 2) & (lead <= 15), "+16-35": (lead >= 16) & (lead <= 35)}

    return {
        "H1": hindcast("2024-04-22"),
        "H2": hindcast("2024-05-26"),
        "A": (times < "2024051600", {"may16-31": may, "jun1-15": jun1, "jun16-30": jun2}),
        "B": (times < "2024060100", {"jun1-15": jun1, "jun16-30": jun2}),
        "C": (times < "2024061600", {"jun16-30": jun2}),
        "S": (~dry, {"secos": dry}),
    }


def ratios(err):
    e = err.astype(np.float64)
    return np.sqrt((e * e).mean(axis=(0, 1, 2))) / OFFICIAL


def metrics(errors, subs):
    """errors: {corte: error (n, 70, 35, 4)}; subs: {corte: {bloque: mascara sobre filas}}."""
    out, per_fold = {}, {}
    for fold, err in errors.items():
        per_fold[fold] = ratios(err)
        out[fold] = 1 - per_fold[fold].mean()
        if len(subs[fold]) > 1:
            for block, mask in subs[fold].items():
                out[f"{fold}/{block}"] = 1 - ratios(err[mask]).mean()
    if all(k in out for k in ("A/may16-31", "B/jun1-15", "C")):
        out["3 bloques"] = np.mean([out["A/may16-31"], out["B/jun1-15"], out["C"]])
    if all(k in out for k in ("A", "B", "C")):
        out["horizonte"] = np.mean([out["A"], out["B"], out["C"]])
    if "S" in out:
        out["secos"] = out["S"]
    out["total"] = np.mean([out[f] for f in per_fold])
    result = {k: float(v) for k, v in out.items()}
    result["RH,T,U,V"] = np.mean(list(per_fold.values()), axis=0).round(4).tolist()
    return result


def prepare_fold(data, static, fit_mask, needs_ridge, needs_trail=False):
    rows = np.flatnonzero(fit_mask)
    fold = {"rows": rows}
    if needs_trail:
        fold["trailing"] = Trailing(data, static, rows)
    if needs_ridge:
        helper = DownscalingCNN(8, "corrected", True)
        helper.set_preprocessing(static, data.x[rows], data.y[rows], data.hours[rows])
        helper.to(data.device)
        with torch.no_grad():
            delta = torch.cat([
                helper.remapped_anomaly(data.x_t[part], data.hours_t[part])
                for part in torch.as_tensor(rows, device=data.device).split(256)
            ]).double().cpu().numpy()
        scale, p, q, oof = fit_global_ridge(
            data.x[rows], data.y[rows], data.hours[rows],
            helper.x_clim.double().cpu().numpy(), helper.y_clim.double().cpu().numpy(), delta)
        fold.update(scale=scale, p=p, q=q, oof=torch.as_tensor(oof, device=data.device))
    return fold


def build(config):
    window = len(config["offsets"])
    if config["arch"] == "global_cnn":
        return GlobalCNN(config["width"], window)
    if config["arch"] == "day_cnn":
        from proposals.dia_corrida.model import DayCNN

        return DayCNN(config["width"], config["offsets"], profundo=config.get("profundo", False))
    if config["arch"] == "day_global_cnn":
        from proposals.dia_corrida.model import DayGlobalCNN

        return DayGlobalCNN(config["width"], config["offsets"])
    if uses_ridge(config):
        return RidgeCNN(config["width"], config["arch"], ridge_input=config["ridge_input"],
                        window_size=window, ridge_base=config["base"] == "ridge")
    if config["arch"] == "deep_unet":
        return DeepCNN(config["width"], window)
    return DownscalingCNN(config["width"], "corrected", True, architecture=config["arch"],
                          window_size=window)


def ridge_only(data, static, fold):
    """Base global sola: RidgeCNN con la cabeza en cero no corrige nada."""
    rows = fold["rows"]
    model = RidgeCNN(8, "cnn")
    model.set_preprocessing(static, data.x[rows], data.y[rows], data.hours[rows])
    model.to(data.device)
    model.set_ridge(fold["scale"], fold["p"], fold["q"])
    return model.eval()


def train(config, data, static, fold, seed, epochs=None):
    epochs = config["epochs"] if epochs is None else epochs
    schedule = max(config["schedule"], epochs)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = fold["rows"]
    model = build(config)
    model.set_preprocessing(static, data.x[rows], data.y[rows], data.hours[rows])
    if isinstance(model, GlobalCNN):
        model.set_modes(data.x[rows], data.hours[rows])
    model.to(data.device)
    ridge = uses_ridge(config)
    if ridge:
        model.set_ridge(fold["scale"], fold["p"], fold["q"])
    trail = config["trail"]
    if trail:
        # La base pasa a ser remap(GFS) + sesgo reciente, que se suma por fila durante el ajuste.
        model.x_clim.zero_()
        model.y_clim.zero_()
        generator = torch.Generator().manual_seed(seed)
    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)
    model.train()
    params, ema_params = list(model.parameters()), list(ema.parameters())
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=config["wd"])
    steps = (len(rows) + 31) // 32
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["lr"], epochs=schedule, steps_per_epoch=steps)
    rows_t = torch.as_tensor(rows, device=data.device)
    official_t = torch.as_tensor(OFFICIAL, dtype=torch.float32, device=data.device)
    window_t = data.window(config["offsets"])
    recency = config.get("recency", 0)
    if recency:
        age = data.day[rows].max() - data.day[rows]
        prob = np.exp(-age / recency)
        prob = prob / prob.sum()
    for _ in range(epochs):
        if recency:
            # Mismo numero de pasos por epoca; las horas recientes salen mas a menudo.
            order = torch.as_tensor(rng.choice(len(rows), len(rows), p=prob), device=data.device)
        else:
            order = torch.as_tensor(rng.permutation(len(rows)), device=data.device)
        for start in range(0, len(rows), 32):
            local = order[start:start + 32]
            batch = rows_t[local]
            windows = data.x_t[window_t[batch]]
            if config.get("noise", 0.0):
                windows = windows + torch.randn_like(windows) * (config["noise"] * model.x_std.float())
            if ridge:
                # Correccion global fuera de muestra: la red no ve el ajuste de sus propias filas.
                pred = model(windows, data.hours_t[batch], fold["oof"][local])
            else:
                pred = model(windows, data.hours_t[batch])
            if trail:
                gaps = torch.randint(2, 36, (len(batch),), generator=generator).to(data.device)
                pred = pred + fold["trailing"].window(data.day_t[batch], data.hours_t[batch], gaps, trail)[0]
            if config.get("loss", "mse") == "metrica":
                loss = ((pred - data.y_t[batch]) / official_t).square().mean(dim=(0, 1, 2)).add(1e-8).sqrt().mean()
            else:
                loss = ((pred - data.y_t[batch]) / model.y_scale).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for average, current in zip(ema_params, params):
                    average.lerp_(current, 1 - EMA_DECAY)
    return model.eval(), ema


@torch.no_grad()
def predict(model, series, rows, offsets=(-2, -1, 0), batch=64, extra=None):
    """extra: termino por fila (n, 70, 35, 4) que se suma antes de acotar RH, p. ej. el sesgo reciente."""
    window_t = series.window(offsets)
    out = []
    for i, part in enumerate(torch.as_tensor(rows, device=series.device).split(batch)):
        pred = model(series.x_t[window_t[part]], series.hours_t[part]).float()
        if extra is not None:
            pred = pred + extra[i * batch:i * batch + len(part)]
        out.append(pred.cpu().numpy())
    pred = np.concatenate(out)
    pred[..., 0] = pred[..., 0].clip(0, 100)
    return pred


def validation_extra(config, data, fold, rows):
    if not config["trail"]:
        return None
    trailing = fold["trailing"]
    days = data.day_t[torch.as_tensor(rows, device=data.device)]
    return trailing.window(days, data.hours_t[torch.as_tensor(rows, device=data.device)],
                           trailing.gaps(days), config["trail"])[0]


@torch.no_grad()
def ridge_trail_predict(data, fold, rows, gaps=None, length=RIDGE_TRAIL):
    """Base corrected con climatologia reciente + correccion global, para filas dadas."""
    trailing = fold["trailing"]
    rows_t = torch.as_tensor(rows, device=data.device)
    days, hours = data.day_t[rows_t], data.hours_t[rows_t]
    bias, x_clim = trailing.window(days, hours, trailing.gaps(days) if gaps is None else gaps, length)
    x = data.x_t[rows_t]
    scale = torch.as_tensor(fold["scale"], dtype=torch.float32, device=data.device)
    p = torch.as_tensor(fold["p"], dtype=torch.float32, device=data.device)
    q = torch.as_tensor(fold["q"], dtype=torch.float32, device=data.device)
    correction = (((x - x_clim) / scale).reshape(len(rows), -1) @ p @ q).view(-1, *WRF_SHAPE)
    pred = (trailing.remap(x) + bias + correction).cpu().numpy()
    pred[..., 0] = pred[..., 0].clip(0, 100)
    return pred


def hourly_params(data, fold):
    """Correccion horaria de U y V ajustada con las filas del corte (en CPU, float64)."""
    rows = fold["rows"]
    device = data.device

    def remap(a):
        return fold["trailing"].remap(a.to(device)).cpu()

    params = fit_hourly_wind(data.x[rows], data.y[rows], data.hours[rows], remap)
    return {k: v.to(device) for k, v in params.items()}


@torch.no_grad()
def ridge_hour_predict(data, fold, rows, params):
    pred = ridge_trail_predict(data, fold, rows)
    rows_t = torch.as_tensor(rows, device=data.device)
    wind = apply_hourly_wind(params, data.x_t[rows_t], data.hours_t[rows_t]).cpu().numpy()
    pred[..., 2:] += wind
    return pred


def save_errors(folder, key, errors):
    for fold, err in errors.items():
        np.save(folder / f"{key}__{fold}.npy", err.astype(np.float16))


def summary_table(results):
    rows = []
    for name, entry in results.items():
        for kind in ("base", "raw", "ema"):
            if kind not in entry:
                continue
            m = entry[kind]
            row = {"config": f"{name} ({kind})", "total": m["total"]}
            for key in ("3 bloques", "horizonte", "secos", "A", "B", "C"):
                if key in m:
                    row[key] = m[key]
            row["RH,T,U,V"] = " ".join(f"{v:.3f}" for v in m["RH,T,U,V"])
            if "un modelo (total)" in m:
                row["1 modelo"] = m["un modelo (total)"]
            rows.append(row)
    return pd.DataFrame(rows).set_index("config").sort_values("total", ascending=False)


def compare(args, data, static, folds, out, results):
    preds = out / "preds"
    preds.mkdir(exist_ok=True)
    info, subs = {}, {}
    for name in args.folds:
        fit_mask, blocks = folds[name]
        val_mask = np.any(np.stack(list(blocks.values())), axis=0)
        scored = np.flatnonzero(val_mask & (data.hours % 3 == 0))
        info[name] = {"fit": fit_mask, "scored": scored, "truth": data.y[scored]}
        subs[name] = {block: mask[scored] for block, mask in blocks.items()}
    trained = [c for c in args.configs if c in CONFIGS]
    recent = {"ridge_t", "ridge_th"} & set(args.configs)
    needs_trail = bool(recent) or any(CONFIGS[c]["trail"] for c in trained)
    needs_ridge = any(uses_ridge(CONFIGS[c]) for c in trained) or "ridge" not in results or bool(recent)
    prepared = {}
    for name in info:
        began = time.time()
        prepared[name] = prepare_fold(data, static, info[name]["fit"], needs_ridge, needs_trail)
        log(f"corte {name}: {len(prepared[name]['rows'])} horas de ajuste, "
            f"{len(info[name]['scored'])} horas validadas ({time.time() - began:.0f} s)")

    if needs_ridge and "ridge" not in results:
        errors = {name: predict(ridge_only(data, static, prepared[name]), data, info[name]["scored"])
                  - info[name]["truth"] for name in info}
        results["ridge"] = {"base": metrics(errors, subs), "mejor": "base"}
        save_errors(preds, "ridge__base", errors)
        (out / "resultados.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        m = results["ridge"]["base"]
        log(f"--> regresion global sola: total {m['total']:.4f} | 3 bloques {m.get('3 bloques', float('nan')):.4f}")

    if "ridge_t" in args.configs and "ridge_t" not in results:
        errors = {name: ridge_trail_predict(data, prepared[name], info[name]["scored"]) - info[name]["truth"]
                  for name in info}
        results["ridge_t"] = {"base": metrics(errors, subs), "mejor": "base"}
        save_errors(preds, "ridge_t__base", errors)
        (out / "resultados.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        m = results["ridge_t"]["base"]
        log(f"--> regresion global con climatologia reciente: total {m['total']:.4f} | "
            f"3 bloques {m.get('3 bloques', float('nan')):.4f}")

    if "ridge_th" in args.configs and "ridge_th" not in results:
        errors = {}
        for name in info:
            params = hourly_params(data, prepared[name])
            errors[name] = ridge_hour_predict(data, prepared[name], info[name]["scored"], params) - info[name]["truth"]
        results["ridge_th"] = {"base": metrics(errors, subs), "mejor": "base"}
        save_errors(preds, "ridge_th__base", errors)
        (out / "resultados.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        m = results["ridge_th"]["base"]
        log(f"--> regresion reciente + correccion horaria del viento: total {m['total']:.4f} | "
            f"3 bloques {m.get('3 bloques', float('nan')):.4f} | RH,T,U,V {m['RH,T,U,V']}")

    started = time.time()
    for number, name in enumerate(args.configs, 1):
        if name not in CONFIGS:
            continue
        if name in results:
            log(f"{name}: ya estaba en la corrida, se salta")
            continue
        config = CONFIGS[name]
        began = time.time()
        sums = {"raw": {}, "ema": {}}
        singles = {"raw": {}, "ema": {}}
        for fold in info:
            for seed in args.seeds:
                tick = time.time()
                log(f"{name:9s} corte {fold} semilla {seed:2d}  ", end="")
                raw, ema = train(config, data, static, prepared[fold], seed, args.epochs)
                parts = []
                extra = validation_extra(config, data, prepared[fold], info[fold]["scored"])
                for kind, model in (("raw", raw), ("ema", ema)):
                    err = (predict(model, data, info[fold]["scored"], config["offsets"], extra=extra)
                           - info[fold]["truth"])
                    sums[kind][fold] = sums[kind].get(fold, 0) + err / len(args.seeds)
                    value = 1 - ratios(err).mean()
                    singles[kind].setdefault(fold, []).append(value)
                    parts.append(f"{kind} {value:.4f}")
                log("  ".join(parts) + f"  {time.time() - tick:.0f} s")
                del raw, ema
        entry = {}
        for kind in ("raw", "ema"):
            entry[kind] = metrics(sums[kind], subs)
            entry[kind]["un modelo (total)"] = float(np.mean([np.mean(v) for v in singles[kind].values()]))
        best = max(("raw", "ema"), key=lambda k: entry[k]["total"])
        entry["mejor"] = best
        entry["segundos"] = round(time.time() - began)
        # Se guardan ambas versiones para poder evaluar conjuntos fijados en otra corrida.
        save_errors(preds, f"{name}__raw", sums["raw"])
        save_errors(preds, f"{name}__ema", sums["ema"])
        results[name] = entry
        (out / "resultados.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        m = entry[best]
        log(f"--> {name}: total raw {entry['raw']['total']:.4f} | ema {entry['ema']['total']:.4f} | "
            f"3 bloques ({best}) {m.get('3 bloques', float('nan')):.4f} | {entry['segundos']} s | "
            f"{number}/{len(args.configs)} configuraciones, {(time.time() - started) / 60:.0f} min")

    table = summary_table(results)
    table.to_csv(out / "resumen.csv")
    log("\nPromedio de semillas, score con constantes de Kaggle (mayor es mejor)")
    log(table.round(4).to_string())
    return info, subs


def ensemble(results, info, subs, out, steps=15):
    """Seleccion voraz con reemplazo (Caruana et al., 2004) sobre la validacion."""
    preds = out / "preds"
    candidates = {}
    for name, entry in results.items():
        key = f"{name}__{entry['mejor']}"
        files = {fold: preds / f"{key}__{fold}.npy" for fold in info}
        if all(path.exists() for path in files.values()):
            candidates[key] = {fold: np.load(path).astype(np.float32) for fold, path in files.items()}
    chosen, current, best_total = [], None, -np.inf
    for _ in range(steps):
        trials = []
        for key, errors in candidates.items():
            k = len(chosen) + 1
            trial = {fold: errors[fold] if current is None else (current[fold] * (k - 1) + errors[fold]) / k
                     for fold in info}
            trials.append((metrics(trial, subs)["total"], key, trial))
        total, key, trial = max(trials, key=lambda item: item[0])
        if total <= best_total + 1e-5:
            break
        best_total, current = total, trial
        chosen.append(key)
    weights = {key: count / len(chosen) for key, count in Counter(chosen).items()}
    final_metrics = metrics(current, subs)
    single = max(candidates, key=lambda key: results[key.split("__")[0]][key.split("__")[1]]["total"])
    log("\nConjunto elegido con la validacion:")
    for key, weight in sorted(weights.items(), key=lambda item: -item[1]):
        log(f"  {key:16s} peso {weight:.2f}")
    log(f"  total {final_metrics['total']:.4f} | 3 bloques {final_metrics.get('3 bloques', float('nan')):.4f} | "
        f"secos {final_metrics.get('secos', float('nan')):.4f} | RH,T,U,V {final_metrics['RH,T,U,V']}")
    log(f"  mejor configuracion sola: {single} "
        f"(total {results[single.split('__')[0]][single.split('__')[1]]['total']:.4f})")
    (out / "conjunto.json").write_text(json.dumps(
        {"pesos": weights, "validacion": final_metrics}, indent=2), encoding="utf-8")
    return weights


def evaluate_weight_sets(weight_sets, info, subs, out):
    """Score de conjuntos con pesos ya fijados (otra corrida) en los cortes de esta corrida."""
    preds = out / "preds"
    log("\nConjuntos fijados evaluados en estos cortes (sin volver a elegir pesos):")
    rows = []
    for label, weights in weight_sets:
        errors = {fold: sum(w * np.load(preds / f"{key}__{fold}.npy").astype(np.float32)
                            for key, w in weights.items()) / sum(weights.values()) for fold in info}
        m = metrics(errors, subs)
        rows.append({"conjunto": label, **{k: v for k, v in m.items() if not isinstance(v, list)},
                     "RH,T,U,V": " ".join(f"{v:.4f}" for v in m["RH,T,U,V"])})
        log(f"  {label}: total {m['total']:.4f} | " + " | ".join(
            f"{k} {v:.4f}" for k, v in m.items() if k != "total" and not isinstance(v, list)))
    pd.DataFrame(rows).to_csv(out / "conjuntos_fijados.csv", index=False)


def final(args, data, static, weights, out, folder=None):
    with np.load(args.data / "test.npz") as archive:
        test_x, test_times = archive["X"], archive["times"].astype(str)
    Block(test_x, test_times)
    test = Series(test_x, test_times, data.device)
    rows = np.arange(len(test_times))
    # Carpeta nueva en cada corrida: un --resume no pisa el submission anterior.
    folder = folder or out / ("final-" + datetime.now().strftime("%m%d-%H%M"))
    folder.mkdir(parents=True, exist_ok=True)
    names = [key.split("__")[0] for key in weights]
    needs_ridge = any(n in RIDGES or uses_ridge(CONFIGS[n]) for n in names)
    needs_trail = any(n in ("ridge_t", "ridge_th") or (n in CONFIGS and CONFIGS[n]["trail"]) for n in names)
    half = not args.precision_completa
    fold = prepare_fold(data, static, np.ones(len(data.times), dtype=bool), needs_ridge, needs_trail)
    total, members = 0, []
    for key, weight in weights.items():
        name, kind = key.split("__")
        if name in RIDGES:
            if name == "ridge_th":
                rows_fit = fold["rows"]
                model = RidgeHourCNN(8, "cnn")
                model.set_preprocessing(static, data.x[rows_fit], data.y[rows_fit], data.hours[rows_fit])
                model.to(data.device)
                model.set_ridge(fold["scale"], fold["p"], fold["q"])
                model.set_hourly(hourly_params(data, fold))
                model.eval()
            else:
                model = ridge_only(data, static, fold)
            if name in ("ridge_t", "ridge_th"):
                # Climatologia de los ultimos dias del entrenamiento: misma formula que en validacion.
                bias, x_clim = fold["trailing"].after(RIDGE_TRAIL)
                with torch.no_grad():
                    model.x_clim.copy_(x_clim)
                    model.y_clim.copy_(bias + fold["trailing"].remap(x_clim))
            if half:
                round_to_half(model)
            total = total + weight * predict(model, test, rows)
            torch.save(checkpoint(model, half=half), folder / f"{name}.pt")
            members.append({"archivo": f"{name}.pt", "peso": weight})
            continue
        for seed in args.final_seeds:
            raw, ema = train(CONFIGS[name], data, static, fold, seed, args.epochs)
            model = ema if kind == "ema" else raw
            if CONFIGS[name]["trail"]:
                # En test la base usa el sesgo de los ultimos dias del entrenamiento, guardado en y_clim.
                with torch.no_grad():
                    model.y_clim.copy_(fold["trailing"].after(CONFIGS[name]["trail"])[0])
            offsets = CONFIGS[name]["offsets"]
            if half:
                round_to_half(model)
            total = total + weight / len(args.final_seeds) * predict(model, test, rows, offsets)
            filename = f"{name}_{kind}_semilla{seed}.pt"
            torch.save(checkpoint(model, offsets, half=half), folder / filename)
            members.append({"archivo": filename, "peso": weight / len(args.final_seeds)})
            log(f"final: {name} ({kind}) semilla {seed} listo")
    sample = pd.read_csv(args.data / "sample_submission.csv", dtype={"id": str})
    frame = submission_frame(sample, total, test_times)
    csv = folder / "submission.csv"
    frame.to_csv(csv, index=False, float_format="%.3f")
    with zipfile.ZipFile(folder / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv, "submission.csv")
    (folder / "conjunto.json").write_text(json.dumps(members, indent=2), encoding="utf-8")
    if (out / "conjunto.json").exists() and out != folder:
        (folder / "validacion.json").write_text((out / "conjunto.json").read_text(encoding="utf-8"),
                                                encoding="utf-8")
    log(f"\n{len(frame)} filas. Sube {folder / 'submission.zip'} a Kaggle.")


def main():
    global LOG
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO / "data")
    parser.add_argument("--configs", nargs="+", choices=[*CONFIGS, "ridge_t", "ridge_th"], default=None)
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=["A", "B", "C", "S"],
                        help="H1 y H2 son pronosticos retrospectivos (origen 22 abr y 26 may, +2 a +35 dias)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 17, 42])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=[0, 17, 42, 7, 99, 1, 2, 3],
                        help="semillas del conjunto final (mas semillas, menos varianza)")
    parser.add_argument("--epochs", type=int, help="fija las epocas de todo (solo para pruebas)")
    parser.add_argument("--resume", type=Path, help="carpeta de una corrida anterior para continuarla")
    parser.add_argument("--sin-final", action="store_true", help="no entrena el conjunto final")
    parser.add_argument("--quick", action="store_true", help="prueba rapida: 1 epoca, 1 semilla, 3 configuraciones")
    parser.add_argument("--segunda", action="store_true",
                        help="segunda tanda: solo las configuraciones nuevas (usar con --resume)")
    parser.add_argument("--tercera", action="store_true",
                        help="tercera tanda: regresion con climatologia reciente y redes mas anchas (con --resume)")
    parser.add_argument("--cuarta", action="store_true",
                        help="cuarta tanda: rama global y correccion horaria del viento (con --resume)")
    parser.add_argument("--quinta", action="store_true",
                        help="quinta tanda: ventana de t-3 a t+3 frente a la causal (con --resume o sola)")
    parser.add_argument("--sexta", action="store_true",
                        help="sexta tanda: mas peso a las semanas recientes (con --resume)")
    parser.add_argument("--septima", action="store_true",
                        help="septima tanda: U-Net y rama global mas ancha con la ventana nueva (con --resume)")
    parser.add_argument("--evaluar-pesos", nargs="+", type=Path,
                        help="JSON con pesos fijados ({'pesos': ...}) a evaluar en los cortes de esta corrida")
    parser.add_argument("--precision-completa", action="store_true",
                        help="guarda los pesos finales en float32 (por defecto float16, la mitad de tamano)")
    parser.add_argument("--solo-final", type=Path,
                        help='solo entrena el conjunto de este JSON ({"pesos": {...}}) y escribe el submission')
    parser.add_argument("--salida", type=Path, help="carpeta para el conjunto de --solo-final")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.configs = list(args.configs) if args.configs else list(CONFIGS)
    if args.segunda:
        args.configs = SECOND_ROUND
    if args.tercera:
        args.configs = THIRD_ROUND
    if args.cuarta:
        args.configs = FOURTH_ROUND
    if args.quinta:
        args.configs = FIFTH_ROUND
    if args.sexta:
        args.configs = SIXTH_ROUND
    if args.septima:
        args.configs = SEVENTH_ROUND
    weight_sets = []
    for path in args.evaluar_pesos or []:
        weights = json.loads(path.read_text(encoding="utf-8"))["pesos"]
        weight_sets.append((str(path), weights))
        for key in weights:
            name = key.split("__")[0]
            if name not in args.configs:
                args.configs.append(name)
    if args.quick:
        if args.cuarta:
            args.configs = ["ridge_th", "gcnn96"]
        elif args.tercera:
            args.configs = ["ridge_t", "t_cnn"]
        else:
            args.configs = ["cnn", "r_cnn", "ri_cnn"] if not args.segunda else ["dunet32", "rc_cnn64", "cnn64c"]
        args.seeds, args.final_seeds, args.epochs = [0], [0], 1
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("PyTorch no detecta la GPU. Revisa la instalacion con CUDA o usa --device cpu.")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.solo_final:
        weights = json.loads(args.solo_final.read_text(encoding="utf-8"))["pesos"]
        unknown = [k for k in weights if k.split("__")[0] not in (*CONFIGS, *RIDGES)]
        if unknown:
            raise SystemExit(f"Configuraciones desconocidas: {unknown}")
        out = args.salida or REPO / "runs" / "gpu_sweep" / ("final-" + datetime.now().strftime("%m%d-%H%M%S"))
        out.mkdir(parents=True, exist_ok=True)
        LOG = out / "registro.txt"
        log(f"Conjunto final de {args.solo_final}: {weights}")
        x, y, times, static = read_training(args.data)
        final(args, Series(x, times, device, y), static, weights, out, folder=out)
        return
    if args.resume:
        out = args.resume if args.resume.is_absolute() else REPO / args.resume
        results = json.loads((out / "resultados.json").read_text(encoding="utf-8"))
    else:
        stamp = datetime.now().strftime("%m%d-%H%M%S")
        out = REPO / "runs" / "gpu_sweep" / (("exp-prueba-" if args.quick else "exp-") + stamp)
        out.mkdir(parents=True, exist_ok=False)
        results = {}
    LOG = out / "registro.txt"
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    log(f"Carpeta: {out}  |  {datetime.now():%Y-%m-%d %H:%M}  |  {' '.join(sys.argv[1:])}")
    x, y, times, static = read_training(args.data)
    if not np.all(times[1:] > times[:-1]):
        raise SystemExit("Las horas de train.npz no estan ordenadas.")
    data = Series(x, times, device, y)
    info, subs = compare(args, data, static, make_folds(x, times), out, results)
    if weight_sets:
        evaluate_weight_sets(weight_sets, info, subs, out)
        return
    if args.sin_final:
        return
    weights = ensemble(results, info, subs, out)
    final(args, data, static, weights, out)


if __name__ == "__main__":
    main()
