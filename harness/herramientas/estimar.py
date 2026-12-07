"""Conjunto voraz sobre una corrida de gpu_sweep y estimado del score de Kaggle.

    python -m harness.herramientas.estimar --run runs/gpu_sweep/exp-1207-003232 [--excluir x y]

Calibración (D-006): el conjunto vigente de Joaquín (gcnn192 ema + ridge_th + cnn192 ema, 1/3 cada uno)
obtuvo 0,4751 local y 0,50429 público; la mezcla 50/50 con Hiroshi, 0,51211. Si ese conjunto de referencia
está en la corrida, su total local se recalcula aquí y el estimado es:
    público Joaquín ≈ 0,50429 + (total_nuevo − total_referencia)
    público mezcla  ≈ 0,51211 + (total_nuevo − total_referencia) / 2
Si no está, se usa la referencia histórica 0,4751.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from proposals.gpu_sweep.exp import make_folds, metrics
from train.cnn import read_training

REF = {"gcnn192__ema": 1 / 3, "ridge_th__base": 1 / 3, "cnn192__ema": 1 / 3}
PUB_J, PUB_MIX, REF_HIST = 0.50429, 0.51211, 0.47512


def load(run, keys, folds):
    return {k: {f: np.load(run / "preds" / f"{k}__{f}.npy").astype(np.float32) for f in folds} for k in keys}


def combo(cands, weights, folds):
    total = sum(weights.values())
    return {f: sum(w * cands[k][f] for k, w in weights.items()) / total for f in folds}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--excluir", nargs="*", default=[])
    p.add_argument("--pasos", type=int, default=20)
    a = p.parse_args()
    results = json.loads((a.run / "resultados.json").read_text(encoding="utf-8"))
    x, _, times, _ = read_training(a.data)
    all_folds = make_folds(x, times)
    folds = [f for f in ("A", "B", "C", "S") if all((a.run / "preds").glob(f"*__{f}.npy"))]
    subs = {}
    hours = np.array([int(t[-2:]) for t in times])
    for f in folds:
        fit, blocks = all_folds[f]
        union = np.zeros(len(times), dtype=bool)
        for m in blocks.values():
            union |= m
        idx = np.flatnonzero(union & (hours % 3 == 0))
        subs[f] = {b: m[idx] for b, m in blocks.items()}
    keys = []
    for name, entry in results.items():
        for kind in ("ema", "raw", "base"):
            k = f"{name}__{kind}"
            if kind in entry and k not in a.excluir and all((a.run / "preds" / f"{k}__{f}.npy").exists() for f in folds):
                keys.append(k)
    cands = load(a.run, keys, folds)
    out = {}
    ref_total = REF_HIST
    if all(k in cands for k in REF):
        ref_total = metrics(combo(cands, REF, folds), subs)["total"]
        out["referencia_recalculada"] = round(ref_total, 5)
    chosen, current, best = [], None, -np.inf
    for _ in range(a.pasos):
        trials = []
        for k in keys:
            n = len(chosen) + 1
            trial = {f: cands[k][f] if current is None else (current[f] * (n - 1) + cands[k][f]) / n for f in folds}
            trials.append((metrics(trial, subs)["total"], k, trial))
        total, k, trial = max(trials, key=lambda t: t[0])
        if total <= best + 1e-5:
            break
        best, current = total, trial
        chosen.append(k)
    weights = {k: c / len(chosen) for k, c in Counter(chosen).items()}
    m = metrics(current, subs)
    delta = m["total"] - ref_total
    out.update({
        "conjunto": weights, "total": round(m["total"], 5),
        "por_corte": {f: round(m[f], 5) for f in folds}, "RH,T,U,V": m["RH,T,U,V"],
        "delta_vs_referencia": round(delta, 5),
        "kaggle_estimado_familia_joaquin": round(PUB_J + delta, 4),
        "kaggle_estimado_mezcla_con_hiroshi": round(PUB_MIX + delta / 2, 4),
    })
    singles = {k: round(results[k.split("__")[0]][k.split("__")[1]]["total"], 5) for k in keys}
    out["individuales"] = dict(sorted(singles.items(), key=lambda kv: -kv[1]))
    (a.run / "estimado.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
