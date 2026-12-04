"""Comparación cronológica a época fija del 1 al 15 de mayo de 2024."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from train.cnn import Block, Config, locate_data, metrics, provenance, read_training, train


def confirm(data, output, device):
    x, y, times, static = read_training(data)
    before = times < "2024050100"
    during = (times >= "2024050100") & (times < "2024051600")
    fit = Block(x[before], times[before], y[before])
    dev = Block(x[during], times[during], y[during])
    rows = dev.hours % 3 == 0
    windows = dev.x[dev.indices[rows]]
    observed = dev.y[rows].astype(np.float64)
    output.mkdir(parents=True, exist_ok=False)
    configs = {
        "compact": Config(epochs=18, schedule_epochs=25),
        "spatial_ridge": Config(architecture="spatial_ridge", epochs=18, schedule_epochs=25),
        "starter": Config(width=64, base="clim", zero_head=False, epochs=21, schedule_epochs=25),
    }
    predictions = {}
    scores = {}
    climatology = None
    for name, config in configs.items():
        directory = output / name
        result = train(config, static, fit, None, device, directory)
        model = load_model(directory / "model.pt", device)
        pred = predict_windows(model, windows, dev.times[rows])
        reference = model.y_clim[dev.hours[rows]].cpu().numpy()
        if climatology is None:
            climatology = ((observed - reference) ** 2).sum(axis=(0, 1, 2))
        else:
            np.testing.assert_array_equal(climatology, ((observed - reference) ** 2).sum(axis=(0, 1, 2)))
        count = int(np.prod(observed.shape[:3]))
        scores[name] = metrics(((observed - pred) ** 2).sum(axis=(0, 1, 2)), climatology, count)
        predictions[name] = pred
        result.update(phase="fixed_may", evaluation=scores[name], fit_times=fit.times.tolist(),
                      evaluation_times=dev.times[rows].tolist(),
                      provenance=provenance(data, device, ("train.npz", "static.npz"), config.architecture))
        (directory / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    average = 0.5 * predictions["compact"] + 0.5 * predictions["starter"]
    scores["average"] = metrics(((observed - average) ** 2).sum(axis=(0, 1, 2)), climatology, count)
    (output / "comparison.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(confirm(locate_data(), args.output, torch.device(args.device)), indent=2))
