"""Mide el aporte de promediar semillas manteniendo un tercio de peso para ridge."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.temporal_embedding.compare import DEV_PERIODS, cnn_checkpoints, evaluate
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, provenance, read_training


SEEDS = (0, 17, 42)
PERIODS = (*DEV_PERIODS, ("2024030100", "2024030800"), ("2024061600", "2024070100"))


def compare(data, output, device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    x, y, times, static = read_training(data)
    meta = provenance(data, device, ("train.npz", "static.npz"))
    for source in (Path(__file__), Path("proposals/temporal_embedding/compare.py"),
                   Path("proposals/weather_embedding/model.py")):
        meta["source_sha256"][source.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    report = {"seeds": SEEDS, "cnn_member_weight": 1 / 9, "ridge_weight": 1 / 3,
              "provenance": meta, "blocks": {}}
    for start, end in PERIODS:
        before, during = times < start, (times >= start) & (times < end)
        fit = Block(x[before], times[before], y[before])
        dev = Block(x[during], times[during], y[during])
        scored = dev.hours % 3 == 0
        timestamps, windows = dev.times[scored], dev.x[dev.indices[scored]]
        days = np.array([t[:8] for t in timestamps])
        truth = dev.y[scored].astype(np.float64)
        folder = output / start
        folder.mkdir()
        ridge = WeatherEmbedding(0).to(device).fit(fit, static)
        linear = predict_windows(ridge, windows, timestamps)
        ref_sse = np.square(truth - ridge.y_clim[dev.hours[scored]].cpu().numpy()).sum((1, 2))
        torch.save(ridge.checkpoint(), folder / "ridge.pt")
        predictions = []
        controls = {}
        checkpoints = {}
        for seed in SEEDS:
            paths = cnn_checkpoints(start, end, seed, fit, dev, static, folder,
                                    device, meta["data_sha256"])
            checkpoints[seed] = {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                 for name, path in paths.items()}
            compact, starter = (predict_windows(load_model(paths[name], device), windows, timestamps)
                                for name in ("compact", "starter"))
            pred = (compact + starter + linear) / 3
            predictions.append(pred)
            controls[seed] = evaluate(pred, truth, ref_sse, days)
        candidate = evaluate(np.mean(predictions, axis=0), truth, ref_sse, days)
        mean_score = float(np.mean([r["total"]["score"] for r in controls.values()]))
        mean_rmse = {key: float(np.mean([r["total"]["rmse"][key] for r in controls.values()]))
                     for key in candidate["total"]["rmse"]}
        daily_delta = {day: score - float(np.mean([r["leave_one_day_out"][day] for r in controls.values()]))
                       for day, score in candidate["leave_one_day_out"].items()}
        report["blocks"][start] = {"end_exclusive": end, "fit_times": fit.times.tolist(),
                                   "evaluation_times": timestamps.tolist(), "controls": controls,
                                   "mean_control_score": mean_score, "mean_control_rmse": mean_rmse,
                                   "candidate": candidate, "leave_one_day_out_delta": daily_delta,
                                   "checkpoints": checkpoints}
        (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(start, "seed0", controls[0]["total"]["score"], "mean control", mean_score,
              "candidate", candidate["total"]["score"], "min daily gain", min(daily_delta.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    compare(args.data, args.output, torch.device(args.device))
