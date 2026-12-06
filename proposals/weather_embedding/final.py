"""Ajusta el promedio de tres modelos y exporta sus predicciones locales."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from app.downscaling import load_model
from proposals.weather_embedding.model import WeatherEmbedding
from train.cnn import Block, Config, FILES, export_submission, provenance, read_training, train


def run(data, output, device, temporal=False, average_seeds=False):
    output.mkdir(parents=True, exist_ok=False)
    x, y, times, static = read_training(data)
    fit = Block(x, times, y)
    members = []
    record = {}
    seeds = (0, 17, 42) if average_seeds else (0,)
    for name, config in {
        "compact": Config(epochs=18, schedule_epochs=25),
        "starter": Config(width=64, base="clim", zero_head=False, epochs=21, schedule_epochs=25),
    }.items():
        replicas = []
        for seed in seeds:
            label = f"{name}-s{seed}" if average_seeds else name
            directory = output / label
            record[label] = train(replace(config, seed=seed), static, fit, None, device, directory)
            replicas.append(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
        if average_seeds:
            members.append({"architecture": "weather_average", "members": replicas})
        else:
            members.append(replicas[0])
    if temporal:
        from proposals.temporal_embedding.model import TemporalEmbedding

        embedding = TemporalEmbedding()
    else:
        embedding = WeatherEmbedding(0)
    embedding = embedding.to(device).fit(fit, static)
    members.append(embedding.checkpoint())
    path = output / "model.pt"
    torch.save({"architecture": "weather_average", "members": members}, path)
    model = load_model(path, device)
    export_submission(data, model, output / "submission.csv", 32)
    meta = provenance(data, device, FILES)
    for source in (Path(__file__), Path(__file__).with_name("model.py")):
        meta["source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    if temporal:
        source = Path(__file__).parents[1] / "temporal_embedding" / "model.py"
        meta["source_sha256"]["temporal_embedding/model.py"] = hashlib.sha256(source.read_bytes()).hexdigest()
    record.update(provenance=meta, fit_times=times.tolist(), modes=embedding.modes,
                  penalty=embedding.penalty, harmonics=0, trend_lags=[1, 2] if temporal else [],
                  cnn_seeds=list(seeds), weights=[1 / 3] * 3,
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (output / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--temporal", action="store_true", help="Incluir tendencias causales en ridge.")
    variants.add_argument("--average-seeds", action="store_true",
                          help="Promediar las semillas 0, 17 y 42 dentro de cada familia CNN.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.data, args.output, torch.device(args.device), args.temporal, args.average_seeds)
