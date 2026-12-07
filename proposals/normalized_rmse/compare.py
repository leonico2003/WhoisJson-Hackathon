"""Contrasta los checkpoints RMSE con sus controles MSE en los dos cortes de desarrollo."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import VARS, load_model
from train.cnn import Config, DEV_START


def score_from_days(days):
    squared = np.sum([day["sse"] for day in days], axis=0)
    reference = np.sum([day["reference_sse"] for day in days], axis=0)
    return float(1 - np.sqrt(squared / reference).mean())


def compare_pair(control_dir, candidate_dir):
    runs = [json.loads((folder / "results.json").read_text(encoding="utf-8"))
            for folder in (control_dir, candidate_dir)]
    control, candidate = runs
    mse, rmse = (Config(**r["config"]) for r in runs)
    if mse.loss != "mse" or rmse.loss != "rmse" or Config(**{**control["config"], "loss": "rmse"}) != rmse:
        raise ValueError(f"Configuraciones incompatibles en {candidate_dir}")
    for key in ("fit_times", "evaluation_times"):
        np.testing.assert_array_equal(control[key], candidate[key])
    for key in ("data_sha256", "python", "numpy", "torch", "cuda", "device", "tf32", "cudnn_deterministic"):
        if control["provenance"][key] != candidate["provenance"][key]:
            raise ValueError(f"Procedencia incompatible en {key}")
    for name in ("downscaling.py", "windowing.py"):
        if control["provenance"]["source_sha256"][name] != candidate["provenance"]["source_sha256"][name]:
            raise ValueError(f"Cambió {name}")
    models = [load_model(folder / "model.pt") for folder in (control_dir, candidate_dir)]
    for (key, first), (other_key, second) in zip(models[0].named_buffers(), models[1].named_buffers(), strict=True):
        if key != other_key:
            raise ValueError(f"Constantes incompatibles: {key}, {other_key}")
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    summaries = [r["best"]["kaggle"] for r in runs]
    daily = [r["best"]["daily"] for r in runs]
    dates = sorted(daily[0])
    np.testing.assert_array_equal(dates, sorted(daily[1]))
    for date in dates:
        for field in ("hours", "reference_sse"):
            np.testing.assert_array_equal(daily[0][date][field], daily[1][date][field])
    for summary, values in zip(summaries, daily):
        np.testing.assert_allclose(summary["score"], score_from_days(list(values.values())), atol=1e-12, rtol=0)
    excluded = {}
    for date in dates:
        scores = [score_from_days([values[d] for d in dates if d != date]) for values in daily]
        excluded[date] = scores[1] - scores[0]
    return {
        "seed": mse.seed, "epochs": [r["best_epoch"] for r in runs],
        "mse": summaries[0], "rmse": summaries[1],
        "delta_score": summaries[1]["score"] - summaries[0]["score"],
        "delta_rmse": {c: summaries[1]["rmse"][c] - summaries[0]["rmse"][c] for c in VARS},
        "delta_excluding_day": excluded,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, default=Path("runs/normalized_rmse/mse-controls-v1"))
    parser.add_argument("--candidates", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for start in ("2024051600", DEV_START):
        results[start] = [
            compare_pair(args.controls / f"{start}-cnn-s{seed}", args.candidates / f"{start}-rmse-s{seed}")
            for seed in (0, 17, 42)
        ]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
