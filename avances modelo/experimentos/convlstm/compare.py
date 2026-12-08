"""Sustitución emparejada de la CNN compacta por una ConvLSTM con semilla 0."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.temporal_embedding.compare import DEV_PERIODS, cnn_checkpoints, evaluate
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, provenance, read_training, train


def compare(data, output, device):
    output.mkdir(parents=True, exist_ok=False)
    x, y, times, static = read_training(data)
    meta = provenance(data, device, ("train.npz", "static.npz"), "convlstm")
    for source in (Path(__file__), Path("proposals/weather_embedding/model.py"),
                   Path("proposals/temporal_embedding/compare.py")):
        meta["source_sha256"][source.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    report = {"provenance": meta, "seed": 0, "member_weights": [1 / 3] * 3, "blocks": {}}
    for start, end in (*DEV_PERIODS, ("2024061600", "2024070100")):
        development = (start, end) in DEV_PERIODS
        before, during = times < start, (times >= start) & (times < end)
        fit = Block(x[before], times[before], y[before])
        dev = Block(x[during], times[during], y[during])
        folder = output / start
        folder.mkdir()
        config = Config(architecture="convlstm", seed=0, epochs=25 if development else 18,
                        schedule_epochs=25)
        history = train(config, static, fit, dev if development else None, device, folder / "convlstm")
        (folder / "convlstm/training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        paths = cnn_checkpoints(start, end, 0, fit, dev, static, folder, device, meta["data_sha256"])
        paths["convlstm"] = folder / "convlstm/model.pt"
        ridge = WeatherEmbedding(0).to(device).fit(fit, static)
        paths["ridge"] = folder / "ridge.pt"
        torch.save(ridge.checkpoint(), paths["ridge"])
        scored = dev.hours % 3 == 0
        dates = dev.times[scored]
        windows = dev.x[dev.indices[scored]]
        truth = dev.y[scored].astype(np.float64)
        days = np.array([t[:8] for t in dates])
        reference = ridge.y_clim[dev.hours[scored]].cpu().numpy()
        ref_sse = np.square(truth - reference).sum((1, 2))
        pred = {name: predict_windows(load_model(path, device), windows, dates)
                for name, path in paths.items()}
        scores = {}
        for name, branch in (("control", "compact"), ("replacement", "convlstm")):
            average = (pred[branch] + pred["starter"] + pred["ridge"]) / 3
            scores[name] = evaluate(average, truth, ref_sse, days)
        members = [torch.load(paths[key], weights_only=True, map_location="cpu")
                   for key in ("convlstm", "starter", "ridge")]
        paths["ensemble"] = folder / "ensemble.pt"
        torch.save({"architecture": "weather_average", "members": members}, paths["ensemble"])
        restored = predict_windows(load_model(paths["ensemble"], device), windows, dates)
        np.testing.assert_allclose(restored, average, atol=5e-5, rtol=1e-6)
        report["blocks"][start] = {
            "end_exclusive": end, "fit_times": fit.times.tolist(), "evaluation_times": dates.tolist(),
            "selection": "best_dev_epoch" if development else "fixed_epochs",
            "scores": scores, "checkpoints": {
                key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for key, path in paths.items()},
        }
        (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(start, {key: value["total"]["score"] for key, value in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    compare(args.data, args.output, torch.device(args.device))
