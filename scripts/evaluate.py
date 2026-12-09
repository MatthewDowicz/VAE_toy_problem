"""Evaluate a saved checkpoint of a trained run on the validation or the test split.

    python scripts/evaluate.py --run-dir runs/regional_snr/weighted_input/seed42 \\
        --benchmarks benchmarks/regional_snr/test --split test --checkpoint final

The test split is for the final comparison only, after the models, hyperparameters,
training budget and evaluation definitions have been frozen.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import _bootstrap  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset", type=Path, help="dataset directory (default: the one trained on)"
    )
    parser.add_argument("--benchmarks", type=Path, help="analytical benchmark of the same split")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--eval-config", type=Path, help="default: the one saved with the run")
    parser.add_argument("--checkpoint", default="final", help="checkpoint name or path")
    parser.add_argument("--group", default="final-evaluation-v1")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--gpu", help="value for CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.split == "test":
        print("NOTE: evaluating the held-out test split. Do not use it for model selection.")

    from ivar_vae.runtime import configure_jax
    from ivar_vae.training import evaluate_run

    configure_jax()
    evaluate_run(
        args.run_dir,
        split=args.split,
        dataset=args.dataset,
        benchmarks=args.benchmarks,
        eval_config=args.eval_config,
        checkpoint=args.checkpoint,
        group=args.group,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()
