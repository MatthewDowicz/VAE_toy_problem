"""Compare trained models with summary tables, paired statistics and figures.

    python scripts/compare_runs.py --runs-dir runs --dataset regional_snr --split val \\
        --seeds 42 43 44 --output reports/results/model_comparison/regional_snr

Reads the evaluations saved by training (validation) or by scripts/evaluate.py (test);
no model is run here. --dataset all compares both heteroscedastic regimes side by side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap
import matplotlib

matplotlib.use("Agg")

from ivar_vae.comparison import gather, write_comparison  # noqa: E402
from ivar_vae.config import MODEL_NAMES, EvaluationConfig  # noqa: E402

ALL = ("variable_snr", "regional_snr")


def main() -> None:
    root = _bootstrap.ROOT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=root / "runs")
    parser.add_argument("--dataset", required=True, help="dataset name, or 'all'")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="models to compare")
    parser.add_argument("--eval-config", type=Path, default=root / "configs/evaluation.yaml")
    parser.add_argument(
        "--output", type=Path, required=True, help="directory for tables and summary.json"
    )
    parser.add_argument(
        "--figures-dir", type=Path, help="directory for the figures (default: --output)"
    )
    parser.add_argument("--format", default="pdf", help="figure file extension")
    args = parser.parse_args()

    runs_by_dataset, contexts = {}, {}
    for dataset in ALL if args.dataset == "all" else (args.dataset,):
        runs, context, missing = gather(
            args.runs_dir, dataset, args.seeds, args.split, models=args.models
        )
        runs_by_dataset[dataset], contexts[dataset] = runs, context
        print(
            f"{dataset}: "
            + ", ".join(f"{model} x{len(results)}" for model, results in runs.items())
        )
        for path in missing:
            print(f"  missing: {path}")
    write_comparison(
        runs_by_dataset,
        contexts,
        EvaluationConfig.from_yaml(args.eval_config),
        args.output,
        args.format,
        args.figures_dir,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
