"""Compara el promedio de cuatro ramas con el control de tres sobre checkpoints emparejados."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from app.downscaling import load_model, model_from_checkpoint, predict_windows
from proposals.temporal_embedding.compare import DEV_PERIODS, evaluate
from train.cnn import Block, provenance, read_training


@torch.inference_mode()
def latency(models, windows, hours, device):
    batch = torch.as_tensor(windows[:24], device=device)
    hour = torch.as_tensor(hours[:24], device=device)
    timings = {name: [] for name in models}
    for i in range(35):
        order = list(models) if i % 2 == 0 else list(reversed(models))
        for name in order:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            models[name](batch, hour)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= 5:
                timings[name].append((perf_counter() - start) * 1000)
    return {name: float(np.median(values)) for name, values in timings.items()}


def compare(data, source, output, device):
    archive = json.loads(source.read_text(encoding="utf-8"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    meta = provenance(data, device, ("train.npz", "static.npz"), "convlstm")
    if archive["provenance"]["data_sha256"] != meta["data_sha256"] or archive["seed"] != 0:
        raise ValueError("La corrida de origen debe usar los mismos datos y semilla 0.")
    for path in (Path(__file__), Path("proposals/weather_embedding/model.py"),
                 Path("proposals/temporal_embedding/compare.py")):
        meta["source_sha256"][path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    x, y, times, _ = read_training(data)
    output.mkdir(parents=True, exist_ok=False)
    names = ("compact", "starter", "ridge", "convlstm")
    report = {"seed": 0, "weights": dict.fromkeys(names, 0.25), "provenance": meta,
              "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "blocks": {}}
    for start, end in (*DEV_PERIODS, ("2024061600", "2024070100")):
        previous = archive["blocks"][start]
        during = (times >= start) & (times < end)
        dev = Block(x[during], times[during], y[during])
        scored = dev.hours % 3 == 0
        dates = dev.times[scored]
        if (previous["end_exclusive"] != end or previous["fit_times"] != times[times < start].tolist()
                or previous["evaluation_times"] != dates.tolist()):
            raise ValueError(f"Fechas distintas en {start}.")
        members = []
        for name in names:
            info = previous["checkpoints"][name]
            path = Path(info["path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"Checkpoint distinto: {path}")
            members.append(torch.load(path, weights_only=True, map_location="cpu"))
        folder = output / start
        folder.mkdir()
        checkpoint = folder / "ensemble.pt"
        torch.save({"architecture": "weather_average", "members": members}, checkpoint)
        models = {
            "control": model_from_checkpoint({"architecture": "weather_average", "members": members[:3]}
                                             ).to(device).eval(),
            "expanded": load_model(checkpoint, device),
        }
        windows = dev.x[dev.indices[scored]]
        truth = dev.y[scored].astype(np.float64)
        reference = members[2]["state_dict"]["y_clim"][dev.hours[scored]].numpy()
        reference_sse = np.square(truth - reference).sum((1, 2))
        days = np.array([t[:8] for t in dates])
        scores = {name: evaluate(predict_windows(model, windows, dates), truth, reference_sse, days)
                  for name, model in models.items()}
        np.testing.assert_allclose(scores["control"]["total"]["score"],
                                   previous["scores"]["control"]["total"]["score"], rtol=0, atol=1e-6)
        report["blocks"][start] = {
            "end_exclusive": end, "selection": previous["selection"],
            "fit_times": previous["fit_times"], "evaluation_times": dates.tolist(),
            "scores": scores, "checkpoint": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        if start == "2024061600":
            report["median_ms_batch24"] = latency(models, windows, dev.hours[scored], device)
        (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(start, {key: value["total"]["score"] for key, value in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--source", type=Path,
                        default=Path("runs/convlstm-substitution-s0-v1/comparison.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    compare(args.data, args.source, args.output, torch.device(args.device))
