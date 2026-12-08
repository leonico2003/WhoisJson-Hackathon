"""Piloto pareado de la CNN-192 de Joaquín con rapidez y dirección."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from app.downscaling import DownscalingCNN
from proposals.blend.mezclar import combinar_campos
from proposals.gpu_sweep import exp
from .especialista_viento import score
from train.cnn import read_training


class PolarCNN(DownscalingCNN):
    def __init__(self, width, window_size):
        super().__init__(width, "corrected", True, window_size=window_size)

    def decode_correction(self, reference, correction):
        thermo = reference[..., :2] + self.y_scale[:2] * correction[..., :2]
        uv = reference[..., 2:]
        speed = torch.linalg.vector_norm(uv, dim=-1)
        # Inversa estable de softplus. En calma se inicializa a 0.05 m/s.
        initial = speed.clamp_min(0.05)
        logit = initial + torch.log(-torch.expm1(-initial))
        speed_out = F.softplus(logit + correction[..., 2] * self.y_scale[2:].mean())
        angle = torch.atan2(uv[..., 1], uv[..., 0]) + correction[..., 3]
        direction = torch.stack((angle.cos(), angle.sin()), dim=-1)
        return torch.cat((thermo, speed_out[..., None] * direction), dim=-1)

    def wind_loss(self, pred, target):
        speed = torch.linalg.vector_norm(target, dim=-1)
        predicted_speed = torch.linalg.vector_norm(pred, dim=-1)
        intensity_loss = ((predicted_speed - speed) / self.y_scale[2:].mean()).square()
        cosine = F.cosine_similarity(pred, target, dim=-1, eps=1e-4)
        return 0.1 * (intensity_loss + speed.clamp(max=1) * (1 - cosine)).mean()


def wind_metrics(prediction, truth):
    metrics = score(prediction, truth)
    uv = prediction[..., 2:]
    target = truth[..., 2:].astype(float)
    speed = np.linalg.norm(uv, axis=-1)
    observed = np.linalg.norm(target, axis=-1)
    metrics["rmse_rapidez"] = float(np.sqrt(np.mean((speed - observed)**2)))
    cross = uv[..., 0] * target[..., 1] - uv[..., 1] * target[..., 0]
    angle = np.arctan2(abs(cross), (uv * target).sum(axis=-1))
    metrics["mae_direccion_grados"] = float(np.degrees(angle[(observed >= 1) & (speed > 0)]).mean())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = read_training(Path("data"))
    bundle = json.loads(Path("models/pesos_conjunto.json").read_text())
    weights, seeds = bundle["pesos"], bundle["semillas"]
    config = dict(exp.CONFIGS["cnn192"], arch="polar_cnn")
    folds = exp.make_folds(x, times)
    report = {}
    for name in ("H1", "H2"):
        folder = Path("runs/mezcla-ventana-h1-h2-v1") / name
        fit, periods = folds[name]
        valid = np.logical_or.reduce(list(periods.values()))
        training = exp.Series(x[fit], times[fit], "cuda", y[fit])
        evaluation = exp.Series(x[valid], times[valid], "cuda")
        rows = np.flatnonzero(evaluation.hours % 3 == 0)
        np.testing.assert_array_equal(evaluation.times[rows], np.load(folder / "horas.npy"))
        truth = y[valid][rows]
        _, ema = exp.train(
            config, training, static, {"rows": np.arange(fit.sum())}, 0,
            model_factory=lambda cfg: PolarCNN(cfg["width"], window_size=len(cfg["offsets"])),
            auxiliary_loss=lambda model, pred, target: model.wind_loss(pred[..., 2:], target[..., 2:]),
        )
        polar = exp.predict(exp.round_to_half(ema), evaluation, rows, config["offsets"])
        np.save(args.salida / f"{name}_polar_0.npy", polar)
        control = np.load(folder / "cnn192_0.npy")
        metrics = {"cnn_uv": wind_metrics(control.astype(float), truth),
                   "cnn_polar": wind_metrics(polar.astype(float), truth)}
        fixed = weights["ridge_th__base"] * np.load(folder / "ridge_th.npy")
        fixed += weights["gcnn192__ema"] * sum(np.load(folder / f"gcnn192_{s}.npy") / len(seeds) for s in seeds)
        h = np.load(folder / "hiroshi.npy")
        for label, member in (("mezcla_uv", control), ("mezcla_polar", polar)):
            group = sum((member if s == 0 else np.load(folder / f"cnn192_{s}.npy")) / len(seeds) for s in seeds)
            blend = combinar_campos(h, fixed + weights["cnn192__ema"] * group)
            metrics[label] = score(blend, truth)
        archived = json.loads((folder / "resultados.json").read_text())
        np.testing.assert_allclose(metrics["mezcla_uv"]["score"], archived["variantes"]["mezcla_causal"]["score"], atol=5e-8, rtol=0)
        report[name] = metrics
        (args.salida / "resultados.json").write_text(json.dumps(report, indent=2))
        print(name, metrics, flush=True)


if __name__ == "__main__":
    main()
