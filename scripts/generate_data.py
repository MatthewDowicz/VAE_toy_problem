"""Generate one synthetic dataset and save it for every later step to reuse.

    python scripts/generate_data.py --config configs/data/regional_snr.yaml --output data/regional_snr

Every model trains on these saved observations; nothing downstream regenerates data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from ivar_vae.config import DataConfig
from ivar_vae.data import SPLITS, write_dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="data config YAML")
    parser.add_argument("--output", type=Path, required=True, help="dataset directory to write")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    args = parser.parse_args()

    config = DataConfig.from_yaml(args.config)
    metadata = write_dataset_dir(config, args.output, tuple(args.splits))
    print(f"{config.name} {config.version} (data_seed {config.data_seed}) -> {args.output}")
    for split, info in metadata["splits"].items():
        print(f"  {split:<5} {info['n']:>7,} spectra   sha256 {info['sha256'][:16]}")
    print(f"  mean training IVAR: {metadata['normalization']['mean_train_ivar']:.6g}")


if __name__ == "__main__":
    main()
