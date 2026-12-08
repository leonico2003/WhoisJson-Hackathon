"""Entrenamiento y exportación del ensamble de todas las familias."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, FILES, HOLDOUT_START, evaluate, export_submission, provenance, read_training, train


def fit_reference(fit, static, directory, device):
    members = {}
    history = {}
    configs = {
        "compact": Config(epochs=18, schedule_epochs=25),
        "starter": Config(width=64, base="clim", zero_head=False, epochs=21, schedule_epochs=25),
        "unet": Config(architecture="residual_unet", epochs=18, schedule_epochs=25),
        "convlstm": Config(architecture="convlstm", epochs=18, schedule_epochs=25),
    }
    for name, config in configs.items():
        history[name] = train(config, static, fit, None, device, directory / name)
        members[name] = torch.load(directory / name / "model.pt", map_location="cpu", weights_only=True)
    ridge = WeatherEmbedding(0).to(device).fit(fit, static)
    members["ridge"] = ridge.cpu().checkpoint()
    (directory / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    torch.save(members, directory / "reference.pt")
    return members


def run(data, output, device, holdout=False, reference_dir=None, reference_only=False):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    x, y, times, static = read_training(data)
    before = times < HOLDOUT_START if holdout else np.ones(len(times), dtype=bool)
    fit = Block(x[before], times[before], y[before])
    inputs = provenance(data, device, ("train.npz", "static.npz"))["data_sha256"]
    if reference_dir:
        manifest = json.loads((reference_dir / "reference.json").read_text())
        path = reference_dir / "reference.pt"
        if (manifest["inputs"] != inputs or manifest["times"] != fit.times.tolist()
                or manifest["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError("La referencia no coincide con el ajuste solicitado.")
        members = torch.load(path, map_location="cpu", weights_only=True)
    else:
        members = fit_reference(fit, static, output, device)
        manifest = dict(inputs=inputs, times=fit.times.tolist(),
                        sha256=hashlib.sha256((output / "reference.pt").read_bytes()).hexdigest())
        (output / "reference.json").write_text(json.dumps(manifest))
    if reference_only:
        return
    from .model import fit_ensemble
    checkpoint, report = fit_ensemble(fit, static, members, device)
    path = output / "model.pt"
    torch.save(checkpoint, path)
    restored = load_model(path, device)
    meta = provenance(data, device, ("train.npz", "static.npz") if holdout else FILES)
    for source in Path(__file__).parent.glob("*.py"):
        meta["source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    report.update(provenance=meta, seed=0, fit_times=fit.times.tolist(),
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if holdout:
        dev = Block(x[~before], times[~before], y[~before])
        report["evaluation_times"] = dev.times.tolist()
        report["ensemble"] = evaluate(restored, dev, 24)
        from proposals.weather_embedding.model import WeatherAverage
        control = WeatherAverage([restored.reference[k] for k in ("compact", "starter", "ridge")])
        control.register_buffer("y_clim", restored.y_clim)
        report["control"] = evaluate(control, dev, 24)
        print("Score", report["ensemble"]["kaggle"]["score"], flush=True)
    else:
        export_submission(data, restored, output / "submission.csv", 32)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, torch.device(args.device), args.holdout, args.reference_dir, args.reference_only)
