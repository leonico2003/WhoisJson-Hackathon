"""Mide la corrección aditiva de U/V por hora y variación local del relieve."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from .especialista_viento import score
from .peso_gfs_viento import calibrate, load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    dates, hour, base, wind, truth, static, splits = load_inputs()
    dem = static["dem"].astype(float)
    roughness = np.sqrt(np.maximum(uniform_filter(dem**2, 9) - uniform_filter(dem, 9)**2, 0))
    thresholds = np.quantile(roughness, [1 / 3, 2 / 3])
    groups = np.searchsorted(thresholds, roughness)
    delta = wind - base[..., 2:]
    residual = truth[..., 2:] - base[..., 2:]
    speed = np.linalg.norm(wind, axis=-1)
    slot = hour // 3
    report = {"umbrales_desviacion_elevacion_m": thresholds.tolist(), "cortes": {}}
    for name, fit, test in splits:
        assert max(dates[fit]) < min(dates[test])
        weights = calibrate(hour[fit], speed[fit], delta[fit], residual[fit], [])[:, 0]
        blend = base.copy()
        blend[..., 2:] += weights[slot, None, None, None] * delta
        errors = (truth[fit, ..., 2:] - blend[fit, ..., 2:])
        by_hour = np.stack([errors[slot[fit] == h].mean(axis=(0, 1, 2)) for h in range(8)])
        by_group = np.stack([
            np.stack([errors[slot[fit] == h][:, groups == g].mean(axis=(0, 1)) for g in range(3)])
            for h in range(8)
        ])
        by_terrain = (by_hour[:, None, :] + by_group) / 2
        results = {}
        for label, correction in (
            ("control_gfs_horario", 0.),
            ("sesgo_hora", by_hour[slot[test], None, None, :]),
            ("sesgo_hora_relieve", by_terrain[slot[test, None, None], groups]),
        ):
            pred = blend[test].copy()
            pred[..., 2:] += correction
            results[label] = score(pred, truth[test])
            high_error = pred[..., 2:][:, groups == 2] - truth[test, ..., 2:][:, groups == 2]
            results[label]["rmse_uv_relieve_alto"] = np.sqrt(np.mean(high_error**2, axis=(0, 1))).tolist()
        report["cortes"][name] = {"mapas_ajuste": int(fit.sum()), "ultimo_ajuste": max(dates[fit]),
                                  "primera_evaluacion": min(dates[test]), "resultados": results,
                                  "correccion_hora_uv": by_hour.tolist(),
                                  "correccion_hora_relieve_uv": by_terrain.tolist()}
        print(name, results, flush=True)
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "resultados.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
