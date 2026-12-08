"""Compara ventanas GFS en la rama ridge y exporta la mezcla 50/50 seleccionada."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.predictor import DownscalingPredictor
from proposals.blend.mezclar import combinar_campos, read
from proposals.global_ridge.model import LAMBDAS, RANK, RidgeHourCNN, load_model, round_to_half
from proposals.gpu_sweep import exp
from .especialista_viento import score
from .mezcla_ventana import guardar_array, hiroshi
from train.cnn import read_training, submission_frame

WINDOWS = {"actual": (0,), "causal": (-2, -1, 0), "centrada": tuple(range(-3, 4))}


def design(series, clim, scale, offsets):
    # Cada hora de la ventana utiliza su propia climatología, también en los bordes.
    a = ((series.x_t.double() - clim[series.hours_t].double()) / scale).flatten(1)
    return a[series.window(offsets)].flatten(1)


def lowrank_dual(a, target):
    """Misma ridge por variable y truncación que fit_lowrank, en el espacio de horas."""
    features = a.shape[1]
    kernel = a @ a.T / features
    eigenvalues, basis = torch.linalg.eigh(kernel)
    eig = eigenvalues.clamp_min(0)[:, None]
    units = torch.tensor(exp.OFFICIAL, dtype=a.dtype).repeat(target.shape[1] // 4)
    penalties = torch.tensor(LAMBDAS, dtype=a.dtype).repeat(target.shape[1] // 4)
    solution = (basis.T @ (target / units)) / (eig + penalties * kernel.diagonal().mean())
    fitted = eig * solution
    values, vectors = torch.linalg.eigh(fitted @ fitted.T)
    right = (vectors[:, -RANK:].T @ fitted) / values[-RANK:, None].sqrt()
    p = a.T @ (basis @ (solution @ right.T)) / features
    q = right * units
    # Los factores de la entrega se almacenan en fp16 y se aplican en fp32.
    return p.float().half().float(), q.float().half().float()


@torch.inference_mode()
def regressions(train, test, static, rows, names, deployed=None):
    fit_rows = np.arange(len(train.times))
    trailing = exp.Trailing(train, static, fit_rows)
    helper = trailing.helper
    clim = helper.x_clim
    anomaly = train.x_t.double() - clim[train.hours_t].double()
    scale = anomaly.square().mean(dim=(0, 1, 2)).sqrt()
    delta = trailing.remap(train.x_t - clim[train.hours_t])
    target = (train.y_t.double() - helper.y_clim[train.hours_t].double() - delta).flatten(1)
    if deployed is None:
        model = RidgeHourCNN()
        model.set_preprocessing(static, train.x, train.y, train.hours)
        model.set_hourly(exp.hourly_params(train, {"rows": fit_rows, "trailing": trailing}))
        bias, recent = trailing.after(exp.RIDGE_TRAIL)
        model.x_clim.copy_(recent)
        model.y_clim.copy_(bias + trailing.remap(recent))
        round_to_half(model)
    else:
        model = load_model(deployed)
    result = {}
    for name in names:
        offsets = WINDOWS[name]
        p, q = lowrank_dual(design(train, clim, scale, offsets), target)
        window = test.window(offsets)[rows]
        anom = ((test.x_t - model.x_clim[test.hours_t]) / scale.float()).flatten(1)
        pieces = []
        for batch, indices in zip(torch.as_tensor(rows).split(64), window.split(64)):
            correction = (anom[indices].flatten(1) @ p @ q).reshape(-1, *exp.WRF_SHAPE)
            current = test.x_t[batch]
            h = test.hours_t[batch]
            field = model.y_clim[h] + (model.remapped_anomaly(current, h) + correction)
            field[..., 2:] += model.hourly(current, h)
            field[..., 0].clamp_(0, 100)
            pieces.append(field.numpy())
        result[name] = np.concatenate(pieces)
    return result


def neural_part(folder, train, test, static, rows, bundle, historical):
    weights, seeds = bundle["pesos"], bundle["semillas"]
    fixed = 0
    for arch in ("gcnn192", "cnn192"):
        group = 0
        for seed in seeds:
            path = folder / f"{arch}_{seed}.npy"
            if not historical and not path.exists():
                config = exp.CONFIGS[arch]
                tr = exp.Series(train.x, train.times, "cuda", train.y)
                ev = exp.Series(test.x, test.times, "cuda")
                _, ema = exp.train(config, tr, static, {"rows": np.arange(len(train.x))}, seed)
                guardar_array(path, exp.predict(round_to_half(ema), ev, rows, config["offsets"]))
                print(arch, seed, flush=True)
            group += np.load(path) / len(seeds)
        fixed += weights[arch + "__ema"] * group
    return fixed


def evaluate(folder, train, test, static, rows, truth, bundle, historical):
    folder.mkdir(parents=True, exist_ok=True)
    if historical:
        np.testing.assert_array_equal(np.load(folder / "horas.npy"), test.times[rows])
    members = regressions(train, test, static, rows, WINDOWS)
    if historical:
        original = np.load(folder / "ridge_th.npy")
        # Distintas rutinas BLAS y redondeo de factores en fp16 pueden diferir ligeramente.
        np.testing.assert_array_less(np.sqrt(((original-members["actual"])**2).mean((0,1,2))), 0.01)
        members["actual"] = original
    fixed = neural_part(folder, train, test, static, rows, bundle, historical)
    hp = folder / "hiroshi.npy"
    if not hp.exists():
        guardar_array(hp, hiroshi(folder, train.x, train.y, train.times, static, test.x, test.times, rows))
    h = np.load(hp)
    metrics = {}
    for k, prediction in members.items():
        blend = combinar_campos(h, fixed + bundle["pesos"]["ridge_th__base"] * prediction)
        metrics[k] = {"ridge": score(prediction.astype(float), truth), "mezcla": score(blend, truth)}
    if historical:
        archived = json.loads((folder / "resultados.json").read_text())["variantes"]["mezcla_causal"]
        np.testing.assert_allclose(metrics["actual"]["mezcla"]["score"], archived["score"], atol=5e-8, rtol=0)
    return metrics


def export(data, static, models, train, choice, out):
    with np.load(data / "test.npz") as archive:
        test = exp.Series(archive["X"], archive["times"].astype(str), "cpu")
    rows = np.arange(len(test.times))
    replacement = regressions(train, test, static, rows, [choice], models / "joaquin/ridge_th.pt")[choice]
    predictor = DownscalingPredictor(models, data / "static.npz", "cuda")
    original, = [(m,w) for m,w in predictor.joaquin if isinstance(m, RidgeHourCNN)]
    old = exp.predict(original[0], exp.Series(test.x, test.times, "cuda"), rows)
    chunks, controls = [], []
    for start in range(0, len(rows), 64):
        lo, hi = max(0, start - 6), min(start + 64, len(rows))
        part = predictor.predict(test.x[lo:hi], test.times[lo:hi], start-lo, incluir_componentes=True)
        j = part["joaquin"] + original[1] * (replacement[start:hi] - old[start:hi])
        chunks.append(combinar_campos(part["hiroshi"], j))
        controls.append(part["Y"])
    sample = pd.read_csv(data / "sample_submission.csv", dtype={"id": str})
    # Replica el formato decimal de train.verificar_mezcla para los medios milésimos.
    def frame(fields):
        maps = np.concatenate(fields)
        result = submission_frame(sample, maps, test.times)
        parts = sample.id.str.split("_", expand=True)
        ti = pd.Index(test.times).get_indexer(parts[0])
        result[["RH","T","U","V"]] = maps[ti, parts[1].astype(int), parts[2].astype(int)]
        return result
    base_csv = models.parent / "submission.csv"
    if base_csv.exists():
        baseline = read(base_csv)
        restored = frame(controls)
        np.testing.assert_allclose(restored.iloc[:, 1:], baseline.iloc[:, 1:], rtol=0, atol=0.000501)
        assert restored.id.equals(baseline.id)
    result = frame(chunks)
    tmp = out / "submission.csv.tmp"
    result.to_csv(tmp, index=False, float_format="%.3f")
    checked = read(tmp)
    assert checked.id.equals(sample.id) and checked.RH.between(0,100).all()
    np.testing.assert_allclose(checked.iloc[:,1:], result.iloc[:,1:], rtol=0, atol=0.000501)
    tmp.replace(out / "submission.csv")
    return len(checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--modelos", type=Path, default=Path("runs/detalle-viento-base-causal/models"))
    parser.add_argument("--fase", choices=("principal", "abril"), default="principal")
    args = parser.parse_args()
    out = args.salida
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = Path("data")
    x,y,t,static = read_training(data)
    folds = exp.make_folds(x,t)
    folds["abril"] = (t < "2024032900", {"abril": (t >= "2024033100") & (t < "2024042300")})
    bundle = json.loads(Path("models/pesos_conjunto.json").read_text())
    path = out / "resultados.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    for fold in (("H1","H2") if args.fase == "principal" else ("abril",)):
        fit, blocks = folds[fold]
        valid = np.logical_or.reduce(list(blocks.values()))
        assert max(t[fit]) < min(t[valid])
        tr = exp.Series(x[fit],t[fit],"cpu",y[fit])
        ev = exp.Series(x[valid],t[valid],"cpu")
        rows = np.flatnonzero(ev.hours % 3 == 0)
        folder = (out if fold == "abril" else Path("runs/mezcla-ventana-h1-h2-v1")) / fold
        report[fold] = evaluate(folder,tr,ev,static,rows,y[valid][rows],bundle,fold != "abril")
        print(fold, report[fold], flush=True)
        path.write_text(json.dumps(report,indent=2))
    if args.fase == "principal":
        choice = max(("causal","centrada"), key=lambda k: np.mean([report[f][k]["mezcla"]["score"] for f in ("H1","H2")]))
        report["ventana_submission"] = choice
        print("Ventana para el CSV:", choice, flush=True)
        report["filas"] = export(data,static,args.modelos,exp.Series(x,t,"cpu",y),choice,out)
        path.write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
