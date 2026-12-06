"""Evalúa tendencias causales frente al mismo ensamble con PCA de la hora actual."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.temporal_embedding.model import TemporalEmbedding
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, metrics, provenance, read_training, train


DEV_PERIODS = (("2024051600", "2024060100"), ("2024060100", "2024061600"))


def cnn_checkpoints(start, end, seed, fit, dev, static, directory, device, hashes):
    archive = Path(f"runs/weather-embedding-dev-v2-s{seed}/comparison.json")
    paths = {}
    if (start, end) in DEV_PERIODS and archive.exists():
        report = json.loads(archive.read_text(encoding="utf-8"))
        previous = report["blocks"][start]
        if (previous["fit_times"] != fit.times.tolist()
                or previous["evaluation_times"] != dev.times[dev.hours % 3 == 0].tolist()
                or report["provenance"]["data_sha256"] != hashes):
            raise ValueError("El control histórico usa otra partición o datos.")
        for key, info in previous["checkpoints"].items():
            path = Path(info["path"])
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]:
                paths[key] = path
    development = (start, end) in DEV_PERIODS
    for key, config in {
        "compact": Config(seed=seed, epochs=25 if development else 18, schedule_epochs=25),
        "starter": Config(seed=seed, epochs=25 if development else 21, schedule_epochs=25,
                          width=64, base="clim", zero_head=False),
    }.items():
        if key not in paths:
            folder = directory / f"{key}-s{seed}"
            history = train(config, static, fit, dev if development else None, device, folder)
            (folder / "training.json").write_text(json.dumps(history), encoding="utf-8")
            paths[key] = folder / "model.pt"
    return paths


def evaluate(pred, truth, reference_sse, days):
    sse = np.square(truth - pred).sum((1, 2))
    pixels = np.prod(truth.shape[1:3])

    def score(mask):
        return metrics(sse[mask].sum(0), reference_sse[mask].sum(0), int(mask.sum() * pixels))

    total = score(np.ones(len(days), bool))
    omitted = {day: score(days != day)["score"] for day in np.unique(days)}
    return dict(total=total, leave_one_day_out=omitted)


def compare(data, output, device, periods, seeds):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y, times, static = read_training(data)
    output.mkdir(parents=True, exist_ok=False)
    meta = provenance(data, device, ("train.npz", "static.npz"))
    for file in (Path(__file__), Path(__file__).with_name("model.py"),
                 Path("proposals/weather_embedding/model.py")):
        meta["source_sha256"][file.as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    report = {"provenance": meta, "modes": 48, "penalty": 0.05, "lags": [1, 2], "blocks": {}}
    for start, end in periods:
        if not start < end <= "2024061600":
            raise ValueError("Se requiere un intervalo anterior a la reserva de junio.")
        fit_rows = times < start
        dev_rows = (times >= start) & (times < end)
        fit = Block(x[fit_rows], times[fit_rows], y[fit_rows])
        dev = Block(x[dev_rows], times[dev_rows], y[dev_rows])
        scored = dev.hours % 3 == 0
        windows = dev.x[dev.indices[scored]]
        dates = dev.times[scored]
        days = np.array([t[:8] for t in dates])
        truth = dev.y[scored].astype(np.float64)
        folder = output / start
        folder.mkdir()
        control = WeatherEmbedding(0).to(device).fit(fit, static)
        candidate = TemporalEmbedding().to(device).fit_with_control(fit, control)
        ref = control.y_clim[dev.hours[scored]].cpu().numpy()
        reference_sse = np.square(truth - ref).sum((1, 2))
        p0 = predict_windows(control, windows, dates)
        pt = predict_windows(candidate, windows, dates)
        torch.save(control.checkpoint(), folder / "pca_h0.pt")
        torch.save(candidate.checkpoint(), folder / "temporal.pt")
        result = dict(fit_times=fit.times.tolist(), evaluation_times=dates.tolist(),
                      control=evaluate(p0, truth, reference_sse, days),
                      temporal=evaluate(pt, truth, reference_sse, days), ensembles={})
        for seed in seeds:
            paths = cnn_checkpoints(start, end, seed, fit, dev, static, folder, device,
                                    meta["data_sha256"])
            pcs = [predict_windows(load_model(paths[key], device), windows, dates)
                   for key in ("compact", "starter")]
            cnn_sum = pcs[0] + pcs[1]
            scores = {key: evaluate((cnn_sum + pred) / 3, truth, reference_sse, days)
                      for key, pred in (("control", p0), ("temporal", pt))}
            scores["checkpoints"] = {key: {"path": str(path),
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                     for key, path in paths.items()}
            result["ensembles"][seed] = scores
            print(start, seed, scores["control"]["total"]["score"],
                  scores["temporal"]["total"]["score"], flush=True)
        report["blocks"][start] = result
        (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--period", nargs=2, metavar=("START", "END"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 17, 42])
    args = parser.parse_args()
    torch.set_num_threads(3)
    compare(args.data, args.output, torch.device(args.device),
            [args.period] if args.period else DEV_PERIODS, args.seeds)
