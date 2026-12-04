"""Comparación temporal emparejada de E02 y la CNN compacta."""

import argparse
from pathlib import Path

from train.cnn import Config, DEV_START, HOLDOUT_START, locate_data, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    data = locate_data()
    args.output.mkdir(parents=True, exist_ok=False)
    for start, end in (("2024051600", DEV_START), (DEV_START, HOLDOUT_START)):
        for seed in (0, 17, 42):
            scores = []
            for architecture in ("cnn", "residual_unet"):
                config = Config(architecture=architecture, seed=seed)
                output = args.output / f"{start}-{architecture}-s{seed}"
                result = run(data, output, config, target_device=args.device, dev_interval=(start, end))
                scores.append(result["best"]["kaggle"]["score"])
            print(f"{start} semilla {seed}: diferencia U-Net menos CNN {scores[1] - scores[0]:+.5f}",
                  flush=True)


if __name__ == "__main__":
    main()
