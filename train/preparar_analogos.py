"""Reconstruye localmente el banco de análogos a partir del train.npz oficial."""
import argparse
from pathlib import Path

import numpy as np
import torch


def guardar_banco(x, rh, times, path):
    rh_u8 = np.round(np.clip(rh, 0, 100) * 2.55).astype(np.uint8)
    torch.save({"X": torch.as_tensor(x, dtype=torch.float32), "Y_rh_u8": torch.from_numpy(rh_u8),
                "times": list(map(str, times))}, path)
    return rh_u8


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--modelos", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.modelos.mkdir(parents=True, exist_ok=True)
    with np.load(args.data / "train.npz") as data:
        guardar_banco(data["X"], data["Y"][..., 0], data["times"], args.modelos / "analog_rh.pt")
