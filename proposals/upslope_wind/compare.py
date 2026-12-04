"""Entrena la ablación de viento sobre la pendiente en los dos bloques de desarrollo."""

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
            run(data, args.output / f"{start}-upslope-s{seed}", Config(seed=seed, upslope_wind=True),
                target_device=args.device, dev_interval=(start, end))


if __name__ == "__main__":
    main()
