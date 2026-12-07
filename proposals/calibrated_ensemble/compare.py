"""Calibración cronológica del peso de ridge en un ensamble meteorológico."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, metrics, provenance, read_training, train


CALIBRATION = [("2024030800", "2024031600"), ("2024031600", "2024040100")]
DEVELOPMENT = [("2024051600", "2024060100"), ("2024060100", "2024061600")]
CONFIRMATION = ("2024040100", "2024041600")
PRIOR = 1 / 3
PENALTY = 0.02


def blocks(data, interval):
    x, y, times, _ = data
    start, end = interval
    before, during = times < start, (times >= start) & (times < end)
    return Block(x[before], times[before], y[before]), Block(x[during], times[during], y[during])


def fit_members(fit, static, folder, device):
    paths = {}
    for kind, config in {
        "compact": Config(epochs=18, schedule_epochs=25),
        "starter": Config(width=64, base="clim", zero_head=False, epochs=21, schedule_epochs=25),
    }.items():
        directory = folder / kind
        result = train(config, static, fit, None, device, directory)
        result["fit_times"] = fit.times.tolist()
        (directory / "training.json").write_text(json.dumps(result), encoding="utf-8")
        paths[kind] = directory / "model.pt"
    ridge = WeatherEmbedding(0).to(device).fit(fit, static)
    paths["ridge"] = folder / "ridge.pt"
    torch.save(ridge.checkpoint(), paths["ridge"])
    return paths


def predictions(dev, paths, device):
    mask = dev.hours % 3 == 0
    windows, times = dev.x[dev.indices[mask]], dev.times[mask]
    outputs = {}
    for name, path in paths.items():
        model = load_model(path, device)
        outputs[name] = predict_windows(model, windows, times).astype(np.float64)
    cnn = (outputs["compact"] + outputs["starter"]) / 2
    reference = model.y_clim[dev.hours[mask]].cpu().numpy()
    return cnn, outputs["ridge"], dev.y[mask].astype(np.float64), reference, times


def calibration_terms(cnn, ridge, truth, reference):
    axes = (0, 1, 2)
    error, difference = cnn - truth, ridge - cnn
    ref_sse = np.square(reference - truth).sum(axes)
    return np.stack([np.square(error).sum(axes), (error * difference).sum(axes),
                     np.square(difference).sum(axes), ref_sse])


def error_correlations(cnn, ridge, truth):
    first = (cnn - truth).reshape(-1, 4)
    second = (ridge - truth).reshape(-1, 4)
    return [float(np.corrcoef(first[:, k], second[:, k])[0, 1]) for k in range(4)]


def weights_from_terms(terms):
    # Minimizar el score invertido (media de RMSE relativos) más contracción al peso 1/3.
    a, b, c, ref = np.sum(terms, axis=0)
    grid = np.unique(np.append(np.linspace(0, 1, 1001), PRIOR))[:, None]
    risk = np.sqrt(np.maximum(a + 2 * grid * b + grid**2 * c, 0) / ref)
    risk += PENALTY * (grid - PRIOR)**2
    return {"equal": np.full(4, PRIOR), "global": np.repeat(grid[risk.mean(1).argmin(), 0], 4),
            "per_channel": grid[risk.argmin(0), 0]}


def evaluate(prediction, truth, reference, times):
    error = np.square(prediction - truth).sum((1, 2))
    baseline = np.square(reference - truth).sum((1, 2))
    area = np.prod(truth.shape[1:3])
    result = metrics(error.sum(0), baseline.sum(0), int(len(error) * area))
    dates = np.array([s[:8] for s in times])
    daily = {}
    for date in np.unique(dates):
        keep = dates != date
        daily[date] = metrics(error[keep].sum(0), baseline[keep].sum(0), int(keep.sum() * area))["score"]
    result["leave_one_day_out"] = daily
    return result


def historical_paths(fit, interval, seed, previous_root, hashes):
    folder = previous_root / f"weather-embedding-dev-v2-s{seed}"
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    block = report["blocks"][interval[0]]
    if block["fit_times"] != fit.times.tolist() or hashes != report["provenance"]["data_sha256"]:
        raise ValueError("El control histórico difiere en fechas o datos.")
    paths = {}
    for name, info in block["checkpoints"].items():
        path = Path(info["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"El checkpoint de control cambió: {path}")
        paths[name] = path
    paths["ridge"] = folder / interval[0] / "pca_h0.pt"
    return paths


def run(data_dir, folder, previous_root, device):
    folder.mkdir(parents=True, exist_ok=False)
    data = read_training(data_dir)
    meta = provenance(data_dir, device, ("train.npz", "static.npz"))
    meta["source_sha256"]["calibration"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    terms = []
    result = {"provenance": meta, "penalty": PENALTY, "calibration": [], "development": {},
              "development_correlations": {}}
    for interval in CALIBRATION:
        fit, dev = blocks(data, interval)
        paths = fit_members(fit, data[3], folder / interval[0], device)
        cnn, ridge, truth, ref, times = predictions(dev, paths, device)
        terms.append(calibration_terms(cnn, ridge, truth, ref))
        result["calibration"].append({"interval": interval, "times": times.tolist(),
                                      "error_correlations": error_correlations(cnn, ridge, truth),
                                      "terms": terms[-1].tolist()})
    weights = weights_from_terms(terms)
    result["weights"] = {key: v.tolist() for key, v in weights.items()}
    print(result["weights"], flush=True)
    for interval in DEVELOPMENT:
        fit, dev = blocks(data, interval)
        for seed in (0, 17, 42):
            paths = historical_paths(fit, interval, seed, previous_root, meta["data_sha256"])
            cnn, ridge, truth, ref, times = predictions(dev, paths, device)
            row = {key: evaluate(cnn + (ridge - cnn) * w, truth, ref, times) for key, w in weights.items()}
            key = f"{interval[0]}-s{seed}"
            result["development"][key] = row
            result["development_correlations"][key] = error_correlations(cnn, ridge, truth)
            print(interval[0], seed, {key: round(v["score"], 5) for key, v in row.items()}, flush=True)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-root", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.data, args.output, args.previous_root, torch.device(args.device))
