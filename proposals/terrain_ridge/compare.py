"""Ablación de VPD y abrigo a igual arquitectura, datos y peso del tercer miembro."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from app.downscaling import load_model, predict_windows
from proposals.terrain_ridge.model import TerrainRidge
from train.cnn import Block, metrics, provenance, read_training


def evaluate(data, output, device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y, times, static = read_training(data)
    metadata = provenance(data, device, ("train.npz", "static.npz"))
    for path in (Path(__file__), Path(__file__).with_name("model.py")):
        metadata["source_sha256"][str(path.name)] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"provenance": metadata, "blocks": {}, "penalty": TerrainRidge.penalty,
              "radius_m": 15000, "calm_ms": 1, "sectors": 8}
    output.mkdir(parents=True, exist_ok=False)
    for start, end in [("2024051600", "2024060100"), ("2024060100", "2024061600")]:
        prior, during = times < start, (times >= start) & (times < end)
        fit = Block(x[prior], times[prior], y[prior])
        dev = Block(x[during], times[during], y[during])
        mask = dev.hours % 3 == 0
        windows, t = dev.x[dev.indices[mask]], dev.times[mask]
        truth = dev.y[mask].astype(np.float64)
        runs = Path("runs")
        pca = load_model(runs / "weather-embedding-dev-v2-s0" / start / "pca_h0.pt", device)
        reference = pca.y_clim[dev.hours[mask]].cpu().numpy()
        ref_sse = np.square(truth - reference).sum((1, 2))
        count = int(np.prod(truth.shape[:3]))
        dates = np.array([s[:8] for s in t])

        def score(pred):
            sse = np.square(pred - truth).sum((1, 2))
            result = metrics(sse.sum(0), ref_sse.sum(0), count)
            result["omit_day"] = {
                str(day): metrics(sse[dates != day].sum(0), ref_sse[dates != day].sum(0),
                                  int((dates != day).sum() * np.prod(truth.shape[1:3])))["score"]
                for day in np.unique(dates)}
            return result

        models = {"pca": predict_windows(pca, windows, t)}
        folder = output / start
        folder.mkdir()
        for name, vpd, shelter in (("local", False, False), ("vpd", True, False),
                                   ("shelter", False, True), ("both", True, True)):
            model = TerrainRidge(vpd, shelter).to(device).fit(fit, static, pca)
            path = folder / f"{name}.pt"
            torch.save(model.checkpoint(), path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            restored = TerrainRidge(saved["vpd"], saved["shelter"])
            restored.load_state_dict(saved["state_dict"])
            models[name] = predict_windows(restored.to(device), windows, t)
        results = {"fit_times": fit.times.tolist(), "evaluation_times": t.tolist(),
                   "member": {name: score(p) for name, p in models.items()}, "ensemble": {}}
        for seed in (0, 17, 42):
            previous = json.loads((runs / f"weather-embedding-dev-v2-s{seed}" / "comparison.json").read_text())
            if previous["provenance"]["data_sha256"] != metadata["data_sha256"]:
                raise ValueError("Los datos del control difieren.")
            control = previous["blocks"][start]
            if control["fit_times"] != results["fit_times"] or control["evaluation_times"] != t.tolist():
                raise ValueError("Las fechas del control difieren.")
            forecasts = []
            for name in ("compact", "starter"):
                member = control["checkpoints"][name]
                path = Path(member["path"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
                    raise ValueError(f"Checkpoint cambiado en {path}")
                forecasts.append(predict_windows(load_model(path, device), windows, t))
            scores = {name: score((forecasts[0] + forecasts[1] + pred) / 3)
                      for name, pred in models.items()}
            np.testing.assert_allclose(scores["pca"]["score"], control["scores"]["average_pca_h0"]["score"],
                                       rtol=0, atol=1e-5)
            results["ensemble"][seed] = scores
        record["blocks"][start] = results
        print(start, {name: round(np.mean([s[name]["score"] for s in results["ensemble"].values()]), 6)
                      for name in models}, flush=True)
    (output / "comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(args.data, args.output, torch.device(args.device))
