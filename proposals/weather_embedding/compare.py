"""Comparación cronológica de embeddings meteorológicos y promedios fijos."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, metrics, provenance, read_training, train


def compare(data, output, device, confirm=False, seed=0):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y, times, static = read_training(data)
    output.mkdir(parents=True, exist_ok=False)
    metadata = provenance(data, device, ("train.npz", "static.npz"))
    for path in (Path(__file__), Path(__file__).with_name("model.py")):
        metadata["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    results = {}
    intervals = [("2024051600", "2024060100"), ("2024060100", "2024061600")]
    if confirm:
        intervals = [("2024041600", "2024050100")]
    for start, end in intervals:
        before = times < start
        during = (times >= start) & (times < end)
        fit = Block(x[before], times[before], y[before])
        dev = Block(x[during], times[during], y[during])
        mask = dev.hours % 3 == 0
        windows, timestamps = dev.x[dev.indices[mask]], dev.times[mask]
        folder = output / start
        folder.mkdir()
        predictions = {}
        checkpoints = {}
        for kind, config in {
            "compact": Config(seed=seed, epochs=18 if confirm else 25, schedule_epochs=25),
            "starter": Config(width=64, base="clim", zero_head=False,
                              seed=seed, epochs=21 if confirm else 25, schedule_epochs=25),
        }.items():
            if kind == "compact":
                source = Path("runs/normalized_rmse/mse-controls-v1") / f"{start}-cnn-s{seed}"
            elif start == "2024060100":
                source = Path(f"runs/dev-starter-s{seed}")
            else:
                source = Path("runs/starter-may-v1") / f"{start}-starter-s{seed}"
            if confirm or not (source / "model.pt").exists():
                source = folder / kind
                history = train(config, static, fit, None if confirm else dev, device, source)
                (source / "training.json").write_text(json.dumps(history), encoding="utf-8")
            else:
                previous = json.loads((source / "results.json").read_text(encoding="utf-8"))
                if (previous["fit_times"] != fit.times.tolist()
                        or previous["evaluation_times"] != dev.times.tolist()
                        or previous["provenance"]["data_sha256"] != metadata["data_sha256"]):
                    raise ValueError(f"El control {source} corresponde a otro corte o dataset.")
            path = source / "model.pt"
            checkpoints[kind] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            model = load_model(path, device)
            predictions[kind] = predict_windows(model, windows, timestamps)
        predictions["cnn_average"] = (predictions["compact"] + predictions["starter"]) / 2
        for harmonics in (0, 2):
            name = f"pca_h{harmonics}"
            model = WeatherEmbedding(harmonics).to(device).fit(fit, static)
            path = folder / f"{name}.pt"
            torch.save(model.checkpoint(), path)
            model = load_model(path, device)
            predictions[name] = predict_windows(model, windows, timestamps)
            predictions[f"average_{name}"] = (2 * predictions["cnn_average"] + predictions[name]) / 3
        truth = dev.y[mask].astype(np.float64)
        reference = model.y_clim[dev.hours[mask]].cpu().numpy()
        reference_sse = np.square(truth - reference).sum((1, 2))
        count = int(np.prod(truth.shape[:3]))
        scores = {}
        daily = {}
        days = np.array([t[:8] for t in timestamps])
        for name, prediction in predictions.items():
            sse = np.square(truth - prediction).sum((1, 2))
            scores[name] = metrics(sse.sum(0), reference_sse.sum(0), count)
            daily[name] = {}
            for day in np.unique(days):
                keep = days != day
                daily[name][day] = metrics(sse[keep].sum(0), reference_sse[keep].sum(0),
                                          int(keep.sum() * np.prod(truth.shape[1:3])))["score"]
        results[start] = dict(scores=scores, leave_one_day_out=daily, checkpoints=checkpoints,
                              fit_times=fit.times.tolist(), evaluation_times=timestamps.tolist())
        print(start, {key: round(value["score"], 5) for key, value in scores.items()}, flush=True)
    result = dict(provenance=metadata, seed=seed, modes=WeatherEmbedding.modes,
                  penalty=WeatherEmbedding.penalty, harmonics=[0, 2], blocks=results)
    (output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--confirm", action="store_true", help="Bloque de abril, CNN a épocas fijas.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    compare(args.data, args.output, torch.device(args.device), args.confirm, args.seed)
