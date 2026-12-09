"""Train one InfoVAE configuration on one saved dataset.

    python scripts/train.py --config configs/base.yaml --model configs/model/weighted_input.yaml \\
        --dataset data/regional_snr --benchmarks benchmarks/regional_snr/val \\
        --seed 42 --group regional-snr-v1

The model, the data and every hyperparameter come from the resolved configuration, which
is saved in the run directory. Nothing about a model is hard-coded here.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import _bootstrap


def parse_args() -> argparse.Namespace:
    root = _bootstrap.ROOT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=root / "configs/base.yaml")
    parser.add_argument("--model", type=Path, required=True, help="model config YAML")
    parser.add_argument("--dataset", type=Path, required=True, help="saved dataset directory")
    parser.add_argument(
        "--benchmarks", type=Path, help="analytical benchmark of the validation split"
    )
    parser.add_argument("--eval-config", type=Path, default=root / "configs/evaluation.yaml")
    parser.add_argument("--seed", type=int, default=42, help="training seed (not the data seed)")
    parser.add_argument("--group", default="ungrouped", help="W&B group / experiment phase")
    parser.add_argument("--output", type=Path, help="run directory (default: runs/<group>/...)")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimization steps")
    parser.add_argument(
        "--regularization-scale",
        type=float,
        default=1.0,
        help="multiply beta_kl and lambda_mmd by this factor",
    )
    parser.add_argument("--beta-kl", type=float, help="override beta_kl (before scaling)")
    parser.add_argument("--lambda-mmd", type=float, help="override lambda_mmd (before scaling)")
    parser.add_argument("--gamma-ivar", type=float, help="override the IVAR reconstruction weight")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--resume", action="store_true", help="continue from training_state.eqx")
    parser.add_argument("--gpu", help="value for CUDA_VISIBLE_DEVICES")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # Leave GPU memory to other runs: these networks need a few hundred megabytes.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    from ivar_vae.config import BaseConfig, ModelConfig, resolve_run_config
    from ivar_vae.data import load_data_config
    from ivar_vae.runtime import configure_jax
    from ivar_vae.training import run_training

    configure_jax()

    model = ModelConfig.from_yaml(args.model)
    output = args.output
    if output is None:
        dataset_name = load_data_config(args.dataset).name
        output = (
            _bootstrap.ROOT / "runs" / args.group / dataset_name / model.name / f"seed{args.seed}"
        )
    run = resolve_run_config(
        BaseConfig.from_yaml(args.config),
        model,
        seed=args.seed,
        dataset=args.dataset,
        output=output,
        group=args.group,
        benchmarks=args.benchmarks,
        eval_config=args.eval_config,
        epochs=args.epochs,
        max_steps=args.max_steps,
        regularization_scale=args.regularization_scale,
        beta_kl=args.beta_kl,
        lambda_mmd=args.lambda_mmd,
        gamma_ivar=args.gamma_ivar,
        wandb_mode=args.wandb_mode,
    )
    run_training(run, resume=args.resume)


if __name__ == "__main__":
    main()
