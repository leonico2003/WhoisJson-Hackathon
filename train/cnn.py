"""Entrenamiento reproducible y evaluación de la CNN de downscaling."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from app.downscaling import (
    ARCHITECTURES, BASES, GFS_SHAPE, VARS, WRF_SHAPE, DownscalingCNN, load_model,
    predict_windows,
)
from app.windowing import window_indices


DEV_START = "2024060100"
HOLDOUT_START = "2024061600"
FILES = ("train.npz", "static.npz", "test.npz", "sample_submission.csv")
RMSE_EPSILON = 1e-8


@dataclass(frozen=True)
class Config:
    width: int = 32
    base: str = "corrected"
    seed: int = 0
    epochs: int = 25
    batch_size: int = 32
    lr: float = 0.002
    weight_decay: float = 0.0001
    zero_head: bool = True
    schedule_epochs: int | None = None
    slopes: bool = False
    wind_weight: float = 0.0
    architecture: str = "cnn"
    loss: str = "mse"
    upslope_wind: bool = False
    window_size: int = 3


@dataclass
class Block:
    x: np.ndarray
    times: np.ndarray
    y: np.ndarray | None = None
    window_size: int = 3

    def __post_init__(self):
        self.indices, self.hours = window_indices(self.times, self.window_size)
        if self.x.shape != (len(self.times), *GFS_SHAPE) or len(self.times) == 0:
            raise ValueError("Dimensiones X/times inválidas.")
        if self.y is not None and self.y.shape != (len(self.times), *WRF_SHAPE):
            raise ValueError("Dimensiones Y/times inválidas.")
        if not np.isfinite(self.x).all() or (self.y is not None and not np.isfinite(self.y).all()):
            raise ValueError("Hay valores no finitos en el bloque.")
        if not (self.times[1:] > self.times[:-1]).all():
            raise ValueError("Los timestamps deben llegar ordenados.")

    def batch(self, rows, device):
        x = torch.as_tensor(self.x[self.indices[rows]], dtype=torch.float32, device=device)
        hours = torch.as_tensor(self.hours[rows], device=device)
        y = torch.as_tensor(self.y[rows], dtype=torch.float32, device=device)
        return x, hours, y


def locate_data():
    candidates = [Path("data"), Path("../data"), Path(".")]
    if os.environ.get("DATA_DIR"):
        candidates.insert(0, Path(os.environ["DATA_DIR"]))
    kaggle = Path("/kaggle/input")
    if kaggle.is_dir():
        candidates.extend(file.parent for file in sorted(kaggle.rglob("train.npz")))
    for directory in candidates:
        if all((directory / file).is_file() for file in FILES):
            return directory.resolve()
    raise FileNotFoundError("Se requieren train.npz, static.npz, test.npz y sample_submission.csv.")


def read_training(data_dir):
    with np.load(data_dir / "train.npz") as archive:
        x, y, times = archive["X"], archive["Y"], archive["times"].astype(str)
    with np.load(data_dir / "static.npz") as archive:
        static = dict(archive)
    if tuple(static["vars"]) != VARS:
        raise ValueError("El orden de variables difiere del oficial.")
    return x, y, times, static


def normalized_mse(pred, true, scale):
    return ((pred - true) / scale).square().mean()


def normalized_rmse(pred, true, scale):
    """Media de cuatro RMSE adimensionales sobre lote y grilla WRF."""
    squared_error = ((pred - true) / scale).square()
    return (squared_error.mean(dim=(0, 1, 2)) + RMSE_EPSILON).sqrt().mean()


LOSSES = {"mse": normalized_mse, "rmse": normalized_rmse}


def wind_loss(pred, true, scale):
    """Error de rapidez normalizado y dirección para vientos observados >= 1 m/s."""
    observed = true[..., 2:]
    forecast = pred[..., 2:]
    speed = torch.linalg.vector_norm(observed, dim=-1)
    pred_speed = torch.linalg.vector_norm(forecast, dim=-1)
    speed_error = (pred_speed - speed).abs().mean() / torch.linalg.vector_norm(scale[2:])
    valid = speed >= 1.0
    # El piso de 0,1 m/s limita el gradiente cuando la predicción está en calma.
    cosine = (forecast * observed).sum(-1) / (pred_speed.clamp_min(0.1) * speed.clamp_min(0.1))
    direction_error = ((1 - cosine.clamp(-1, 1)) * valid).sum() / valid.sum().clamp_min(1)
    return speed_error + direction_error


def metrics(sse, ref_sse, count):
    rmse = np.sqrt(sse / count)
    denominator = np.sqrt(ref_sse / count)
    if not np.isfinite(rmse).all() or not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError("RMSE o denominador climatológico inválido.")
    ratios = rmse / denominator
    return {
        "score": float(1 - ratios.mean()),
        "rmse": dict(zip(VARS, rmse.tolist())),
        "climatology_rmse": dict(zip(VARS, denominator.tolist())),
        "relative_rmse": dict(zip(VARS, ratios.tolist())),
    }


@torch.inference_mode()
def evaluate(model, block, batch_size, reference=None):
    model.eval()
    device = model.grid.device
    sums = np.empty((len(block.times), 4))
    climate = np.empty_like(sums)
    for start in range(0, len(block.times), batch_size):
        rows = slice(start, start + batch_size)
        x, hours, y = block.batch(rows, device)
        pred = model(x, hours) if reference is None else model.reference(x[:, -1], hours, reference)
        sums[rows] = (pred.double() - y).square().sum(dim=(1, 2)).cpu().numpy()
        climate[rows] = (model.y_clim[hours].double() - y).square().sum(dim=(1, 2)).cpu().numpy()
    scored = block.hours % 3 == 0
    size = np.prod(WRF_SHAPE[:2])
    result = {
        "kaggle": metrics(sums[scored].sum(0), climate[scored].sum(0), int(scored.sum() * size)),
        "hourly": metrics(sums.sum(0), climate.sum(0), len(sums) * size),
    }
    days = np.array([t[:8] for t in block.times])
    result["daily"] = {
        str(day): {
            "sse": sums[scored & (days == day)].sum(0).tolist(),
            "reference_sse": climate[scored & (days == day)].sum(0).tolist(),
            "hours": int((scored & (days == day)).sum()),
        }
        for day in np.unique(days[scored])
    }
    return result


def save_checkpoint(path, model):
    torch.save({
        "architecture": model.architecture,
        "width": model.width,
        "base": model.base,
        "slopes": model.slopes,
        "upslope_wind": model.upslope_wind,
        "window_size": model.window_size,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)


def train(config, static, fit, dev, device, output):
    if config.loss not in LOSSES:
        raise ValueError(f"Pérdida desconocida: {config.loss}")
    objective = LOSSES[config.loss]
    if min(config.epochs, config.batch_size) < 1:
        raise ValueError("Las épocas y el lote deben ser positivos.")
    if not np.isfinite(config.wind_weight) or config.wind_weight < 0:
        raise ValueError("El peso auxiliar debe ser finito y no negativo.")
    output.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(config.seed)
    model = DownscalingCNN(config.width, config.base, config.zero_head, config.slopes,
                           config.architecture, upslope_wind=config.upslope_wind,
                           window_size=config.window_size)
    model.set_preprocessing(static, fit.x, fit.y, fit.hours)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps = (len(fit.times) + config.batch_size - 1) // config.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, epochs=config.schedule_epochs or config.epochs, steps_per_epoch=steps
    )
    history = []
    best_score = -np.inf
    best_epoch = config.epochs
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, config.epochs + 1):
        started = perf_counter()
        model.train()
        order = rng.permutation(len(fit.times))
        total_loss = torch.zeros((), device=device)
        for start in range(0, len(order), config.batch_size):
            rows = order[start:start + config.batch_size]
            x, hours, y = fit.batch(rows, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, hours)
            loss = objective(pred, y, model.y_scale)
            if config.wind_weight:
                loss = loss + config.wind_weight * wind_loss(pred, y, model.y_scale)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach() * len(rows)
        record = {"epoch": epoch, "loss": float(total_loss) / len(order)}
        if dev is not None:
            record["validation"] = evaluate(model, dev, config.batch_size)
            score = record["validation"]["kaggle"]["score"]
            if score > best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(output / "model.pt", model)
        record["seconds"] = round(perf_counter() - started, 2)
        history.append(record)
        status = f" · score {score:.5f}" if dev is not None else ""
        print(f"{output.name} {epoch:02d}/{config.epochs} · pérdida {record['loss']:.5f}"
              f"{status} · {record['seconds']:.2f} s", flush=True)
    if dev is None:
        save_checkpoint(output / "model.pt", model)
    return {
        "config": asdict(config),
        "rmse_epsilon": RMSE_EPSILON if config.loss == "rmse" else None,
        "best_epoch": best_epoch,
        "best": history[best_epoch - 1].get("validation"),
        "history": history,
        "parameter_count": sum(param.numel() for param in model.parameters()),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None
        ),
    }


def submission_frame(sample, predictions, times):
    if tuple(sample.columns) != ("id", *VARS) or sample["id"].duplicated().any():
        raise ValueError("Columnas o IDs de submission inválidos.")
    if predictions.shape != (len(times), *WRF_SHAPE) or not np.isfinite(predictions).all():
        raise ValueError("Predicciones no finitas o con dimensiones incorrectas.")
    times = np.asarray(times, dtype=str)
    _, hours = window_indices(times)
    ids = sample["id"]
    if not ids.str.fullmatch(r"[0-9]{10}_[0-9]{2}_[0-9]{2}").fillna(False).all():
        raise ValueError("Formato de ID inválido.")
    parts = ids.str.split("_", expand=True)
    index = pd.Index(times).get_indexer(parts[0])
    row = parts[1].to_numpy(dtype=np.intp)
    col = parts[2].to_numpy(dtype=np.intp)
    if (index < 0).any() or (row >= 70).any() or (col >= 35).any():
        raise ValueError("Un ID apunta fuera del tensor de predicción.")
    counts = np.bincount(index, minlength=len(times))
    if not np.array_equal(counts, (hours % 3 == 0) * np.prod(WRF_SHAPE[:2])):
        raise ValueError("La cobertura de horas y celdas difiere de la plantilla oficial.")
    values = predictions[index, row, col].astype(np.float64).round(3)
    frame = pd.DataFrame(values, columns=VARS, index=sample.index)
    frame.insert(0, "id", ids)
    return frame


def export_submission(data_dir, model, output, batch_size):
    with np.load(data_dir / "test.npz") as archive:
        x, times = archive["X"], archive["times"].astype(str)
    test = Block(x, times, window_size=model.window_size)
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": str})
    pred = predict_windows(model, test.x[test.indices], test.times, batch_size)
    frame = submission_frame(sample, pred, times)
    temp = output.with_suffix(".tmp")
    frame.to_csv(temp, index=False, float_format="%.3f")
    restored = pd.read_csv(temp, dtype={"id": str}, float_precision="round_trip")
    if not restored["id"].equals(frame["id"]):
        raise ValueError("Los IDs cambiaron al releer el CSV.")
    np.testing.assert_allclose(restored[list(VARS)], frame[list(VARS)], atol=1e-5, rtol=0)
    os.replace(temp, output)
    print(f"{output} · {len(frame)} filas", flush=True)


def provenance(data_dir, device, files, architecture="cnn"):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    hashes = {}
    for name in files:
        with (data_dir / name).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            hashes[name] = digest.hexdigest()
    app = Path(__file__).resolve().parents[1] / "app"
    source_files = (Path(__file__), app / "downscaling.py", app / "windowing.py")
    if architecture == "residual_unet":
        source_files += (app.parent / "proposals/residual_unet/model.py",)
    elif architecture in ("two_heads", "four_heads"):
        source_files += (app.parent / "proposals/grouped_heads/model.py",)
    elif architecture == "spatial_ridge":
        source_files += (app.parent / "proposals/spatial_ridge/model.py",)
    return {
        "commit": commit,
        "data_sha256": hashes,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": "float32; métricas acumuladas en float64",
        "cudnn_deterministic": True,
        "tf32": False,
    }


def run(data_dir, output, config, phase="dev", target_device="auto", dev_interval=None):
    if phase not in ("dev", "holdout", "final"):
        raise ValueError("Fase inválida.")
    if dev_interval is not None and (phase != "dev" or not dev_interval[0] < dev_interval[1] <= HOLDOUT_START):
        raise ValueError("El intervalo de desarrollo debe terminar antes de la reserva.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if target_device == "auto" else target_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitado, pero PyTorch no tiene acceso a un dispositivo CUDA.")
    x, y, times, static = read_training(data_dir)
    if phase == "dev":
        start, end = dev_interval or (DEV_START, HOLDOUT_START)
        fit_mask = times < start
        eval_mask = (times >= start) & (times < end)
        if not eval_mask.any():
            raise ValueError("El intervalo de desarrollo no contiene horas.")
    elif phase == "holdout":
        fit_mask = times < HOLDOUT_START
        eval_mask = ~fit_mask
    else:
        fit_mask = np.ones(len(times), dtype=bool)
        eval_mask = ~fit_mask
    fit = Block(x[fit_mask], times[fit_mask], y[fit_mask], window_size=config.window_size)
    evaluation = (Block(x[eval_mask], times[eval_mask], y[eval_mask], window_size=config.window_size)
                  if eval_mask.any() else None)
    result = train(config, static, fit, evaluation if phase == "dev" else None, device, output)
    model = load_model(output / "model.pt", device)
    if phase == "holdout":
        result["best"] = evaluate(model, evaluation, config.batch_size)
    if phase == "final":
        export_submission(data_dir, model, output / "submission.csv", config.batch_size)
    result["phase"] = phase
    result["provenance"] = provenance(data_dir, device, FILES if phase == "final" else FILES[:2],
                                      config.architecture)
    result["fit_times"] = fit.times.tolist()
    result["evaluation_times"] = times[eval_mask].tolist()
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("dev", "holdout", "final"), default="dev")
    parser.add_argument("--base", choices=BASES, default="corrected")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="cnn")
    parser.add_argument("--loss", choices=LOSSES, default="mse")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--schedule-epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=3, help="número de mapas horarios consecutivos")
    parser.add_argument("--starter-init", action="store_true")
    parser.add_argument("--slopes", action="store_true", help="añade las pendientes este y norte del DEM")
    parser.add_argument("--upslope-wind", action="store_true", help="añade U dz/dx + V dz/dy en WRF")
    parser.add_argument("--wind-weight", type=float, default=0.0, help="peso de la pérdida auxiliar de viento")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = Config(architecture=args.architecture, width=args.width, base=args.base, seed=args.seed, epochs=args.epochs,
                    batch_size=args.batch_size, zero_head=not args.starter_init, loss=args.loss,
                    schedule_epochs=args.schedule_epochs, slopes=args.slopes, wind_weight=args.wind_weight,
                    upslope_wind=args.upslope_wind, window_size=args.window_size)
    result = run(args.data or locate_data(), args.output, config, args.phase, args.device)
    if result["best"]:
        print(json.dumps(result["best"]["kaggle"], indent=2), flush=True)


if __name__ == "__main__":
    main()
