"""Valida un submission (.csv o .zip) contra data/sample_submission.csv antes de subirlo.

    python -m harness.herramientas.validar_envio runs/envios/v5_.../submission.zip
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    sample = pd.read_csv(Path("data/sample_submission.csv"), dtype={"id": str})
    for ruta in sys.argv[1:]:
        sub = pd.read_csv(ruta, dtype={"id": str})
        fallas = []
        if list(sub.columns) != ["id", "RH", "T", "U", "V"]:
            fallas.append(f"columnas {list(sub.columns)}")
        if len(sub) != len(sample) or len(sub) != 646800:
            fallas.append(f"{len(sub)} filas")
        elif not (sub["id"].values == sample["id"].values).all():
            fallas.append("ids distintos o en otro orden")
        v = sub[["RH", "T", "U", "V"]]
        if v.isna().any().any() or not np.isfinite(v.to_numpy()).all():
            fallas.append("valores vacios o no finitos")
        if (v["RH"] < 0).any() or (v["RH"] > 100).any():
            fallas.append("RH fuera de 0-100")
        if not v["T"].between(230, 320).all():
            fallas.append("T fuera de rango Kelvin")
        if v[["U", "V"]].abs().max().max() > 60:
            fallas.append("viento fuera de rango")
        medias = v.mean().round(2).to_dict()
        print(f"{'OK ' if not fallas else 'MAL'} {ruta} | medias {medias}" + ("" if not fallas else f" | {'; '.join(fallas)}"))


if __name__ == "__main__":
    main()
