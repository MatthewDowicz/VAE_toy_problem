"""Validate a dataset and its analytical benchmark before any network is trained.

Checks the intrinsic population, the noise generator, the independence of noise and
alpha, the weighted MLE and the exact posterior. Exits non-zero if any check fails, in
which case VAE training should not begin.

    python scripts/validate_data.py --dataset data/regional_snr --split val \\
        --output reports/results/data_validation/regional_snr

    python scripts/validate_data.py --data configs/data/regional_snr.yaml

``--dataset`` validates the saved observations that the models train on. ``--data``
generates the splits from a configuration instead. The pre-training figures are written
by ``scripts/make_initial_figures.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import _bootstrap

from ivar_vae.config import DataConfig
from ivar_vae.data import (
    SPLITS,
    SpectralModel,
    dataset_checksum,
    generate_split,
    load_data_config,
    load_split,
)
from ivar_vae.validation import validate_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="saved dataset directory")
    source.add_argument("--data", type=Path, help="data config YAML, to generate the splits from")
    parser.add_argument(
        "--split",
        "--splits",
        dest="splits",
        nargs="+",
        default=["train", "val"],
        choices=SPLITS,
        help="splits to validate (the test split stays reserved by default)",
    )
    parser.add_argument("--output", type=Path, help="directory for validation_report.json")
    parser.add_argument(
        "--wandb-mode",
        default="disabled",
        choices=("online", "offline", "disabled"),
        help="also record the checks in the data-validation group",
    )
    args = parser.parse_args()

    if args.dataset is not None:
        config = load_data_config(args.dataset)
        splits = {split: load_split(args.dataset, split) for split in args.splits}
    else:
        config = DataConfig.from_yaml(args.data)
        splits = {split: generate_split(config, split) for split in args.splits}
    model = SpectralModel.from_config(config)
    report = {"config": asdict(config), "splits": {}}
    all_ok = True

    for split, dataset in splits.items():
        checksum = dataset_checksum(dataset)
        checks = validate_split(dataset, model, config)
        print(f"\n{config.name} / {split}: {len(dataset):,} spectra, sha256 {checksum[:16]}")
        for check in checks:
            status = "ok" if check.ok else "FAIL"
            print(f"  [{status:>4}] {check.name:<56} {check.value:>12.5g}   ({check.expected})")
        all_ok &= all(check.ok for check in checks)
        report["splits"][split] = {
            "n": len(dataset),
            "sha256": checksum,
            "checks": {
                check.name: {"value": check.value, "ok": check.ok, "expected": check.expected}
                for check in checks
            },
        }

    report["all_ok"] = bool(all_ok)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "validation_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {path}")

    if args.wandb_mode != "disabled":
        from ivar_vae.config import BaseConfig
        from ivar_vae.tracking import log_summary_run

        wandb = BaseConfig.from_yaml(_bootstrap.ROOT / "configs/base.yaml").wandb
        for split, entry in report["splits"].items():
            checks = {
                f"validation/{name}": check["value"] for name, check in entry["checks"].items()
            }
            checks["validation/all_ok"] = float(all(c["ok"] for c in entry["checks"].values()))
            log_summary_run(
                project=wandb.project,
                entity=wandb.entity,
                mode=args.wandb_mode,
                group="data-validation",
                name=f"{config.name}-{split}",
                job_type="data_validation",
                config={"dataset": report["config"], "split": split, "sha256": entry["sha256"]},
                metrics=checks,
                directory=args.output
                or _bootstrap.ROOT / "reports" / "results" / "data_validation",
            )

    print("\nall checks passed" if all_ok else "\nVALIDATION FAILED - do not start training")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
