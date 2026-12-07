"""Mezcla de dos o mas submissions con pesos fijos, con las verificaciones de formato.

    python -m proposals.blend.mezclar --entradas nuestro.zip hiroshi.csv --pesos 0.5 0.5 \
        --salida runs/blend/mezcla_50_50

Acepta .csv o .zip (con un solo csv adentro). Los pesos se normalizan para sumar 1. RH queda
acotada entre 0 y 100. Escribe submission.csv, submission.zip y mezcla.json con el detalle.
Los pesos deben fijarse antes de mirar el ranking publico (a priori o con validacion).
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ["RH", "T", "U", "V"]
OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])
ROWS = 646_800


def combinar_campos(hiroshi, joaquin):
    """Replica el 50/50 de dos submissions individuales escritos con tres decimales."""
    if hiroshi.shape != joaquin.shape or hiroshi.shape[-1] != len(VARIABLES):
        raise ValueError("Las dos predicciones deben tener la misma forma y cuatro variables.")
    # Hiroshi exporta con round(3) en float32; Joaquín redondea tras convertir a float64.
    h = hiroshi.astype(np.float32, copy=False).round(3).astype(np.float64).round(3)
    j = joaquin.astype(np.float64).round(3)
    blend = (h + j) * 0.5
    blend[..., 0] = blend[..., 0].clip(0, 100)
    return blend


def read(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                raise SystemExit(f"{path} debe tener un solo csv adentro.")
            with archive.open(names[0]) as handle:
                frame = pd.read_csv(handle, dtype={"id": str})
    else:
        frame = pd.read_csv(path, dtype={"id": str})
    if list(frame.columns) != ["id", *VARIABLES] or len(frame) != ROWS:
        raise SystemExit(f"{path}: se esperaban {ROWS} filas y columnas id, RH, T, U, V.")
    if frame[VARIABLES].isna().any().any():
        raise SystemExit(f"{path} tiene valores vacios.")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entradas", nargs="+", type=Path, required=True)
    parser.add_argument("--pesos", nargs="+", type=float, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--muestra", type=Path, default=Path("data/sample_submission.csv"),
                        help="sample_submission.csv para verificar el orden de los ids")
    args = parser.parse_args()
    if len(args.entradas) != len(args.pesos) or min(args.pesos) < 0 or sum(args.pesos) <= 0:
        raise SystemExit("Un peso no negativo por entrada.")
    frames = [read(p) for p in args.entradas]
    ids = frames[0]["id"].values
    for path, frame in zip(args.entradas[1:], frames[1:]):
        if not (frame["id"].values == ids).all():
            raise SystemExit(f"{path}: los ids no coinciden en orden con {args.entradas[0]}.")
    if args.muestra.exists():
        sample = pd.read_csv(args.muestra, dtype={"id": str}, usecols=["id"])
        if not (sample["id"].values == ids).all():
            raise SystemExit("Los ids no siguen el orden de sample_submission.csv.")
    weights = np.array(args.pesos) / sum(args.pesos)
    blend = sum(w * f[VARIABLES].to_numpy(np.float64) for w, f in zip(weights, frames))
    blend[:, 0] = blend[:, 0].clip(0, 100)
    out = pd.DataFrame(blend, columns=VARIABLES)
    out.insert(0, "id", ids)
    args.salida.mkdir(parents=True, exist_ok=True)
    csv = args.salida / "submission.csv"
    out.to_csv(csv, index=False, float_format="%.3f")
    with zipfile.ZipFile(args.salida / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv, "submission.csv")
    # Diferencias entre entradas: cuanto mas distintas, mas puede ganar la mezcla.
    report = {"entradas": [str(p) for p in args.entradas], "pesos": weights.tolist(), "diferencias": {}}
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            d = frames[i][VARIABLES].to_numpy(np.float64) - frames[j][VARIABLES].to_numpy(np.float64)
            rms = np.sqrt((d * d).mean(axis=0))
            report["diferencias"][f"{i}-{j}"] = dict(zip(VARIABLES, rms.round(4).tolist()))
            print(f"rms diferencia {args.entradas[i].name} vs {args.entradas[j].name}: "
                  + " ".join(f"{v} {r:.3f}" for v, r in zip(VARIABLES, rms)))
    (args.salida / "mezcla.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(out)} filas, pesos {weights.round(3).tolist()}. Sube {args.salida / 'submission.zip'}")


if __name__ == "__main__":
    main()
