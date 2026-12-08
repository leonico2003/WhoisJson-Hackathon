"""Mide el cambio de ventana de CNN-192 dentro de la mezcla de entrega, por corte histórico."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from proposals.blend.mezclar import combinar_campos
from proposals.gpu_sweep import exp
from proposals.global_ridge.model import RidgeHourCNN, round_to_half
from train.cnn import read_training


def ejecutar(source, scope):
    exec(compile(source, "submission_notebook.ipynb", "exec"), scope)


def dividir(source, marca):
    if source.count(marca) != 1:
        raise ValueError(f"Revisar la sección del notebook que contiene {marca!r}")
    inicio, fin = source.split(marca)
    return inicio, marca + fin


def hiroshi(folder, x, y, times, static, valid_x, valid_times, rows):
    """Ejecuta las recetas originales. Las fechas de postproceso se adaptan al corte."""
    cells = json.loads((exp.REPO / "train/submission_notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    src = {i: "".join(cells[i]["source"]) for i in (2, 4, 6, 8, 10)}
    models = folder / "models"
    models.mkdir(exist_ok=True)
    scope = dict(Xtr=x, Ytr=y, ttr=times, Xte=valid_x, tte=valid_times,
                 st=static, dem=static["dem"].astype(np.float32), MODELS_DIR=models,
                 DEV="cuda", QUICK=False, VARS=["RH", "T", "U", "V"])
    ejecutar(dividir(src[2], "roots = ")[0], scope)
    helpers = dividir(src[2], "from train.filas_tabulares import")[1]
    ejecutar(dividir(helpers, "os.chdir(RAIZ)")[0], scope)
    ejecutar(src[4], scope)
    # Primero se construyen los retardos en todas las horas disponibles del GFS.
    for key in ("Xte", "tte", "Wte", "Xm3_te", "Xm6_te", "th_te", "gd_te"):
        scope[key] = scope[key][rows]
    ejecutar(src[6], scope)
    training, post = dividir(src[8], "# --- 4B.")
    ejecutar(dividir(training, "for spec in SPECS:")[0], scope)
    for spec in scope["SPECS"]:
        name = spec[0]
        members = []
        files = []
        for seed in spec[9]:
            path = folder / f"{name}_s{seed}.npy"
            if not path.exists():
                print(f"Entrenando {folder.name} {name} s{seed}", flush=True)
                pred, _ = scope["train_and_predict_dl"](*spec[:9], [seed], *spec[10:])
                guardar_array(path, pred)
            members.append(np.load(path))
            files.append(f"{name}_s{seed}.pt")
        scope["preds_te"][name] = np.mean(members, axis=0)
        scope["manifest"][name] = files

    trees, oof = dividir(post, "blocks_oof = [")
    ejecutar(trees, scope)
    # Tres bloques contiguos, con el embargo original de 48 h, dentro del ajuste.
    days = pd.to_datetime(times, format="%Y%m%d%H").normalize().unique()
    blocks = np.array_split(days.to_numpy(), 3)
    scope["blocks_oof"] = [(str(i), str(days_part[0]), str(pd.Timestamp(days_part[-1])
                            + pd.Timedelta(hours=23))) for i, days_part in enumerate(blocks)]
    oof = dividir(oof, "for bname, s_str, e_str in blocks_oof:")[1]
    oof_training, correction = dividir(oof, "mj_mask = ")
    ejecutar(oof_training, scope)
    # Mayo-junio ocupa los últimos 61 días calendario de la entrega original.
    scope["mj_mask"] = scope["ts_tr"] >= days[-1] - pd.Timedelta(days=60)
    ejecutar(dividir(correction, "pix_bias_mj = ")[1], scope)
    ejecutar(dividir(src[10], "sample = pd.read_csv")[0], scope)
    return scope["P_te"]


def guardar_array(path, array):
    if not np.isfinite(array).all():
        raise ValueError(f"Predicción no finita en {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array)
    os.replace(tmp, path)


def joaquin(folder, x, y, times, static, valid_x, valid_times, rows):
    """Mismos pesos, recetas, semillas y cuantización que en el conjunto de entrega."""
    training = exp.Series(x, times, "cuda", y)
    evaluation = exp.Series(valid_x, valid_times, "cuda")
    params = json.loads((exp.REPO / "models/pesos_conjunto.json").read_text(encoding="utf-8"))
    seeds = params["semillas"]
    ridge_path = folder / "ridge_th.npy"
    fold = exp.prepare_fold(training, static, np.ones(len(times), dtype=bool),
                            needs_ridge=not ridge_path.exists(), needs_trail=not ridge_path.exists())
    if not ridge_path.exists():
        model = RidgeHourCNN(8, "cnn")
        model.set_preprocessing(static, x, y, training.hours)
        model.cuda()
        model.set_ridge(fold["scale"], fold["p"], fold["q"])
        model.set_hourly(exp.hourly_params(training, fold))
        bias, x_clim = fold["trailing"].after(exp.RIDGE_TRAIL)
        model.x_clim.copy_(x_clim)
        model.y_clim.copy_(bias + fold["trailing"].remap(x_clim))
        guardar_array(ridge_path, exp.predict(round_to_half(model).eval(), evaluation, rows))
    groups = {}
    for name in ("gcnn192", "cnn192", "cnn192_centrada"):
        config = exp.CONFIGS["cnn192" if name == "cnn192_centrada" else name].copy()
        if name == "cnn192_centrada":
            config["offsets"] = (-3, -2, -1, 1, 2, 3, 0)
        total = 0
        for seed in seeds:
            path = folder / f"{name}_{seed}.npy"
            if not path.exists():
                print(f"Entrenando {folder.name} {name} s{seed}", flush=True)
                raw, ema = exp.train(config, training, static, fold, seed)
                guardar_array(path, exp.predict(round_to_half(ema), evaluation, rows, config["offsets"]))
                del raw, ema
            total = total + np.load(path) / len(seeds)
        groups[name] = total
    weights = params["pesos"]
    fixed = weights["gcnn192__ema"] * groups["gcnn192"] + weights["ridge_th__base"] * np.load(ridge_path)
    return [fixed + weights["cnn192__ema"] * groups[k] for k in ("cnn192", "cnn192_centrada")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--cortes", nargs="+", choices=("H1", "H2"), default=["H2", "H1"])
    args = parser.parse_args()
    x, y, times, static = read_training(args.data)
    folds = exp.make_folds(x, times)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for name in args.cortes:
        fit, blocks = folds[name]
        val = np.logical_or.reduce(list(blocks.values()))
        vt = times[val]
        if max(times[fit]) >= min(vt):
            raise ValueError(f"Solapamiento temporal en {name}")
        rows = np.flatnonzero(np.array([int(t[-2:]) for t in vt]) % 3 == 0)
        folder = args.salida / name
        folder.mkdir(parents=True, exist_ok=True)
        inputs = (folder, x[fit], y[fit], times[fit], static, x[val], vt, rows)
        path = folder / "hiroshi.npy"
        if not path.exists():
            guardar_array(path, hiroshi(*inputs))
        h = np.load(path)
        a, b = joaquin(*inputs)
        rh = a.copy()
        rh[..., 0] = b[..., 0]
        truth = y[val][rows]
        report = {"fin_ajuste": times[fit][-1], "horas_ajuste": int(fit.sum()),
                  "mapas": len(rows), "primer_mapa": vt[rows[0]], "ultimo_mapa": vt[rows[-1]],
                  "denominadores": exp.OFFICIAL.tolist(), "variantes": {}}
        if not all(p.shape == truth.shape and np.isfinite(p).all() for p in (h, a, b)):
            raise ValueError("Dimensiones o valores inválidos")
        for label, pred in (("hiroshi", h), ("joaquin_causal", a), ("joaquin_centrada", b),
                            ("mezcla_causal", combinar_campos(h, a)), ("mezcla_centrada", combinar_campos(h, b)),
                            ("mezcla_RH", combinar_campos(h, rh))):
            rmse = np.sqrt(((pred.astype(np.float64) - truth) ** 2).mean(axis=(0, 1, 2)))
            report["variantes"][label] = {"rmse": rmse.tolist(), "score": float(1 - (rmse / exp.OFFICIAL).mean())}
        np.save(folder / "horas.npy", vt[rows])
        (folder / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, report, flush=True)


if __name__ == "__main__":
    main()
