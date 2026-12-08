"""Entrena la candidata con todos los datos de entrenamiento y prepara su ZIP para Kaggle."""
import argparse
import json
import msvcrt
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO / "data"
HIROSHI = REPO / "runs/blend/hiroshi_exp21_22c.zip"
OUTPUT = ROOT / "envio_ruido"
COLUMNS = ["id", "RH", "T", "U", "V"]


def check_zip(path, ids):
    with ZipFile(path) as archive:
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        if len(names) != 1 or not names[0].lower().endswith(".csv"):
            raise ValueError(f"Se esperaba un CSV dentro de {path}")
        with archive.open(names[0]) as stream:
            frame = pd.read_csv(stream, dtype={"id": str})
    if list(frame.columns) != COLUMNS or not frame["id"].equals(ids):
        raise ValueError(f"Las columnas o los identificadores difieren de la muestra oficial en {path}")
    values = frame[COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not frame["RH"].between(0, 100).all():
        raise ValueError(f"Predicciones fuera de formato en {path}")


def prepare():
    from comparar import PAIRS, SEEDS

    ids = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"], dtype={"id": str})["id"]
    if not ids.is_unique or ids.isna().any():
        raise ValueError("La muestra oficial debe tener identificadores únicos")
    check_zip(HIROSHI, ids)
    joaquin = ROOT / "final_joaquin_ruido"
    weights = {"ridge_th__base": 0.25, "gcnn192__raw": 0.25}
    weights.update({f"{noise}__{version}": 0.25 for _, noise, version in PAIRS})
    recipe = {"pesos": weights, "semillas": list(SEEDS), "precision_completa": True}
    joaquin.mkdir(exist_ok=True)
    config = joaquin / "receta.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != recipe:
        raise SystemExit(f"La receta guardada en {config} es diferente")
    config.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    pred = joaquin / "submission.zip"
    if not ((joaquin / "conjunto.json").is_file() and pred.is_file()):
        subprocess.run([sys.executable, "-B", "-u", "-m", "proposals.gpu_sweep.exp",
                        "--solo-final", str(config), "--final-seeds", *map(str, SEEDS),
                        "--precision-completa", "--data", str(DATA), "--salida", str(joaquin)],
                       cwd=ROOT / "codigo_equipo", check=True)
    check_zip(pred, ids)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp)
        subprocess.run([sys.executable, "-B", "-m", "proposals.blend.mezclar",
                        "--entradas", str(HIROSHI), str(pred), "--pesos", "0.5", "0.5",
                        "--muestra", str(DATA / "sample_submission.csv"), "--salida", str(stage)],
                       cwd=REPO, check=True)
        check_zip(stage / "submission.zip", ids)
        for name in ["mezcla.json", "submission.csv", "submission.zip"]:
            (stage / name).replace(OUTPUT / name)
    print(f"ZIP final verificado para subir a Kaggle: {OUTPUT / 'submission.zip'}", flush=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with (ROOT / "control.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Hay otra ejecución del pipeline en curso")
        prepare()


if __name__ == "__main__":
    main()

