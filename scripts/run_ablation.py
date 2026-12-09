"""Expand an experiment file into runs, and run them across the available GPUs.

    python scripts/run_ablation.py --config configs/experiments/primary_ablation.yaml --dry-run
    python scripts/run_ablation.py --config configs/experiments/primary_ablation.yaml --skip-completed

A manifest under runs/manifests/ records every run: model, data regime, seed, output
directory, overrides, exact command and status. --dry-run prints the commands without
running them, so individual runs can also be submitted to a batch system.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import _bootstrap

from ivar_vae.experiments import execute, plan_experiment, write_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and their commands")
    parser.add_argument("--skip-completed", action="store_true", help="leave finished runs alone")
    parser.add_argument(
        "--resume", action="store_true", help="continue interrupted runs from their last checkpoint"
    )
    parser.add_argument("--gpus", default="0,1", help="comma-separated GPU indices")
    parser.add_argument("--jobs-per-gpu", type=int, default=3, help="concurrent runs on each GPU")
    parser.add_argument("--models", nargs="+", help="only these models")
    parser.add_argument("--datasets", nargs="+", help="only these datasets")
    parser.add_argument("--seeds", nargs="+", type=int, help="only these seeds")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument(
        "--manifest", type=Path, help="manifest path (default: runs/manifests/<name>.json)"
    )
    args = parser.parse_args()

    experiment, runs = plan_experiment(args.config, args.wandb_mode)
    runs = [
        run
        for run in runs
        if (not args.models or run.model in args.models)
        and (not args.datasets or run.dataset in args.datasets)
        and (not args.seeds or run.seed in args.seeds)
    ]
    manifest = (
        args.manifest or _bootstrap.ROOT / "runs" / "manifests" / f"{experiment['name']}.json"
    )

    print(f"{experiment['name']}: {len(runs)} runs")
    for run in runs:
        print(f"  [{run.status:<9}] {run.group:<24} {run.label}")
    if args.dry_run:
        print("\ncommands:")
        for run in runs:
            print("  " + shlex.join(run.command))
        return 0

    failures = execute(
        experiment,
        runs,
        manifest,
        gpus=args.gpus.split(","),
        jobs_per_gpu=args.jobs_per_gpu,
        skip_completed=args.skip_completed,
        resume=args.resume,
    )
    write_manifest(manifest, experiment, runs)
    print(f"manifest: {manifest}")
    print("all runs completed" if not failures else f"{failures} runs FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
