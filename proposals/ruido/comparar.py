"""Comparación pareada de las dos arquitecturas y niveles de ruido publicados por el equipo."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "codigo_equipo"))
from proposals.gpu_sweep import exp

PAIRS = [("gcnn192_w7", "gcnn192_w7_n15", "ema"), ("cnn192_w7", "cnn192_w7_n10", "raw")]
SEEDS = (0, 17, 42)

def score(e):
    return float(1 - exp.ratios(e).mean())

def split(times, fold):
    cutoff = {"B": "2024060100", "C": "2024061600"}[fold]
    end = {"B": "2024061600", "C": "2024070100"}[fold]
    scored = np.array([int(t[-2:]) % 3 == 0 for t in times])
    idx = np.flatnonzero((times >= cutoff) & (times < end) & scored)
    all_eval = np.flatnonzero((times >= cutoff) & (times < "2024070100") & scored)
    if not (len(idx) and np.all(times[1:] > times[:-1])):
        raise ValueError("Tiempos no válidos")
    return cutoff, idx, all_eval

def save_array(path, value):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, value)
    tmp.replace(path)

def train_fold(fold):
    if not torch.cuda.is_available():
        raise RuntimeError("Hace falta CUDA")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, times, static = exp.read_training(REPO / "data")
    cutoff, idx, _ = split(times, fold)
    series = exp.Series(x, times, torch.device("cuda"), y)
    fit = {"rows": np.flatnonzero(times < cutoff)}
    out = ROOT / ("redes_" + fold)
    out.mkdir(exist_ok=True)
    save_array(out / "times.npy", times[idx])
    for control, noise, version in PAIRS:
        base = exp.CONFIGS[control]
        variant = exp.CONFIGS[noise]
        assert dict(variant, noise=0.0) == base
        for name in [control, noise]:
            config = exp.CONFIGS[name]
            assert not exp.uses_ridge(config) and not config["trail"]
            for seed in SEEDS:
                path = out / f"{name}_{version}_{seed}.npy"
                if path.exists():
                    continue
                print(f"{fold} {name} {version} semilla {seed}", flush=True)
                raw, ema = exp.train(config, series, static, fit, seed)
                model = {"raw": raw, "ema": ema}[version]
                err = exp.predict(model, series, idx, config["offsets"]) - y[idx]
                if err.shape != y[idx].shape or not np.isfinite(err).all():
                    raise ValueError("Predicción inválida")
                save_array(path, err)
                print(f"score individual {score(err):.6f}", flush=True)
                del model, raw, ema

def metrics(e):
    r = exp.ratios(e)
    return {"score": float(1-r.mean()), "RMSE_por_variable": dict(zip(("RH", "T", "U", "V"), (r*exp.OFFICIAL).tolist()))}

def evaluate(fold):
    hist = REPO / "runs/gpu_sweep/exp-1206-095628"
    reference = json.loads((hist / "resultados.json").read_text(encoding="utf-8"))
    _, y, times, _ = exp.read_training(REPO / "data")
    _, idx, all_eval = split(times, fold)
    day_times = times[idx]
    dest = ROOT / ("redes_" + fold)
    assert np.array_equal(np.load(dest / "times.npy"), day_times)
    def saved(name, version):
        arr = np.load(hist / "preds" / f"{name}__{version}__{fold}.npy").astype(np.float32)
        if arr.shape != y[all_eval].shape or abs(score(arr)-reference[name][version][fold]) > 1e-4:
            raise ValueError("Error guardado incompatible con el corte")
        return arr[np.searchsorted(all_eval, idx)]
    common = saved("ridge_th","base") + saved("gcnn192","raw")
    j = [common.copy(), common.copy()]
    for control, noise, version in PAIRS:
        for k, name in enumerate([control, noise]):
            avg = np.mean([np.load(dest / f"{name}_{version}_{s}.npy") for s in SEEDS], axis=0)
            j[k] += avg
    j = [v * 0.25 for v in j]
    ht = np.load(ROOT / ("hiroshi_" + fold) / "times.npy").astype(str)
    if not np.all(ht[1:] > ht[:-1]):
        raise ValueError("Orden de horas Hiroshi")
    pos = np.searchsorted(ht, day_times)
    assert np.array_equal(ht[pos], day_times)
    ph = np.load(ROOT / ("hiroshi_" + fold) / "pred.npy", mmap_mode="r")[pos]
    assert ph.shape == y[idx].shape and np.isfinite(ph).all()
    eh = ph - y[idx]
    control_mix, noise_mix = [(eh + v) * 0.5 for v in j]
    half_noise = (control_mix + noise_mix) * 0.5
    errors = {"hiroshi": eh, "joaquin_control": j[0], "joaquin_ruido": j[1],
              "mezcla_control": control_mix, "mezcla_con_ruido": noise_mix, "mezcla_mitad_ruido": half_noise}
    days = np.array([t[:8] for t in day_times])
    report = {"corte": fold, "primera": str(day_times[0]), "ultima": str(day_times[-1]), "horas": len(idx),
              "dias": len(np.unique(days)), "por_modelo": {name:metrics(e) for name,e in errors.items()},
              "delta_primario": score(noise_mix) - score(control_mix),
              "delta_por_dia": {str(d):score(noise_mix[days==d])-score(control_mix[days==d]) for d in np.unique(days)}}
    path = ROOT / f"resultado_{fold}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accion", choices=["entrenar", "evaluar"])
    parser.add_argument("corte", choices=["B","C"])
    args = parser.parse_args()
    (train_fold if args.accion == "entrenar" else evaluate)(args.corte)

