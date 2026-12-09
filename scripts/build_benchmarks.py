"""Compute and cache the analytical benchmarks for one split of a saved dataset.

    python scripts/build_benchmarks.py --dataset data/regional_snr --split val \\
        --eval-config configs/evaluation.yaml --output benchmarks/regional_snr/val

The exact posterior never changes during training, so this runs once per dataset and
split. The test split is reserved for the final evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from ivar_vae.benchmarks import build_benchmark, save_benchmark
from ivar_vae.config import EvaluationConfig
from ivar_vae.data import SPLITS, load_data_config, load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="saved dataset directory")
    parser.add_argument("--split", default="val", choices=SPLITS)
    parser.add_argument(
        "--eval-config", type=Path, default=_bootstrap.ROOT / "configs/evaluation.yaml"
    )
    parser.add_argument("--output", type=Path, required=True, help="benchmark directory to write")
    parser.add_argument(
        "--wandb-mode",
        default="disabled",
        choices=("online", "offline", "disabled"),
        help="also record the reference metrics in the analytical-benchmarks group",
    )
    args = parser.parse_args()

    if args.split == "test":
        print("NOTE: building the held-out test benchmark. Do not use it for model selection.")
    config = load_data_config(args.dataset)
    dataset = load_split(args.dataset, args.split)
    benchmark = build_benchmark(
        dataset, config, EvaluationConfig.from_yaml(args.eval_config), args.split
    )
    save_benchmark(benchmark, args.output)

    full = benchmark.metrics["full"]
    print(f"{config.name} / {args.split}: {len(dataset):,} spectra -> {args.output}")
    for key in (
        "mle_alpha_rmse",
        "cmle_alpha_rmse",
        "bayes_alpha_rmse",
        "bayes_flux_rmse",
        "posterior_alpha_w1",
        "posterior_dispersion_ratio",
        "posterior_mean_dispersion_ratio",
    ):
        print(f"  {key:<34} {full[key]:.5f}")
    print(f"  sensitivity: {benchmark.metadata['sensitivity']}")

    if args.wandb_mode != "disabled":
        from ivar_vae.config import BaseConfig
        from ivar_vae.tracking import log_summary_run

        wandb = BaseConfig.from_yaml(_bootstrap.ROOT / "configs/base.yaml").wandb
        url = log_summary_run(
            project=wandb.project,
            entity=wandb.entity,
            mode=args.wandb_mode,
            group="analytical-benchmarks",
            name=f"{config.name}-{args.split}",
            job_type="analytical",
            config=benchmark.metadata,
            metrics={f"oracle/{key}": value for key, value in full.items()},
            directory=args.output,
        )
        print(f"  W&B: {url or args.wandb_mode}")


if __name__ == "__main__":
    main()
