"""Print the headline validation metrics of every run of an experiment.

python scripts/summarize_runs.py --config configs/experiments/regularization_pilot.yaml
python scripts/summarize_runs.py --config configs/experiments/primary_ablation.yaml --output summary.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from ivar_vae.comparison import to_markdown
from ivar_vae.experiments import plan_experiment, summarize_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML")
    parser.add_argument("--columns", nargs="+", help="only these columns")
    parser.add_argument("--output", type=Path, help="also write the table as Markdown")
    args = parser.parse_args()

    experiment, runs = plan_experiment(args.config)
    rows = summarize_runs(runs)
    if args.columns:
        rows = [
            {k: v for k, v in row.items() if k in ("run", "status", *args.columns)} for row in rows
        ]
    table = to_markdown(rows)
    print(f"{experiment['name']}: {len(runs)} runs\n")
    print(table)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"# {experiment['name']}\n\n{experiment['description']}\n\n{table}")


if __name__ == "__main__":
    main()
