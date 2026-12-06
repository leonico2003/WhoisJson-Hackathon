"""Scores de los checkpoints ya evaluados, según los retardos disponibles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.temporal_embedding.model import TemporalEmbedding
from train.cnn import Block, metrics, read_training


def diagnose(directory, seed, data, device):
    report = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    x, y, times, _ = read_training(data)
    result = {}
    for start, record in report["blocks"].items():
        dates = np.array(record["evaluation_times"])
        keep = (times >= start) & (times <= dates[-1])
        block = Block(x[keep], times[keep], y[keep])
        scored = block.hours % 3 == 0
        np.testing.assert_array_equal(block.times[scored], dates)
        missing = (block.indices[scored, :-1] == block.indices[scored, -1:]).any(1)
        windows = block.x[block.indices[scored]]
        truth = block.y[scored].astype(np.float64)
        members = record["ensembles"][str(seed)]["checkpoints"]
        cnn_sum = sum(predict_windows(load_model(info["path"], device), windows, dates)
                      for info in members.values())
        current = load_model(directory / start / "pca_h0.pt", device)
        temporal = TemporalEmbedding().to(device)
        checkpoint = torch.load(directory / start / "temporal.pt", map_location=device, weights_only=True)
        temporal.load_state_dict(checkpoint["state_dict"])
        ref_sse = np.square(truth - current.y_clim[block.hours[scored]].cpu().numpy()).sum((1, 2))
        result[start] = {}
        for label, model in (("control", current), ("temporal", temporal)):
            pred = (cnn_sum + predict_windows(model, windows, dates)) / 3
            sse = np.square(truth - pred).sum((1, 2))
            for group, mask in (("complete", ~missing), ("missing", missing)):
                entry = result[start].setdefault(group, {"hours": int(mask.sum())})
                if mask.any():
                    entry[label] = metrics(sse[mask].sum(0), ref_sse[mask].sum(0),
                                           int(mask.sum() * np.prod(truth.shape[1:3])))
    path = directory / f"gaps-s{seed}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    diagnose(args.directory, args.seed, args.data, torch.device(args.device))
