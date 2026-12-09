"""Generate the pre-training figures that describe the statistical problem.

No neural networks are involved. Every dataset figure uses the validation split; the
test split stays reserved.

    reports/figures/
        data_validation/   figures 1-4: intrinsic data and the observational process
        analytical/        figures 5-7: optimal inference and population recovery
        supplementary/     pixel-noise residuals and posterior calibration

Figures 5 and 7 and the supplementary plots are written once per heteroscedastic noise
regime; the wavelength-dependent (``regional_snr``) versions are the primary ones.

    python scripts/make_initial_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from ivar_vae import plotting  # noqa: E402
from ivar_vae.config import DataConfig  # noqa: E402
from ivar_vae.data import SpectralModel, generate_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT = "val"
SPLIT_LABEL = "validation split"
# Config name -> how the regime is named in figures. The first is the primary regime.
REGIMES = {
    "regional_snr": "Wavelength-dependent noise",
    "variable_snr": "Spectrum-dependent noise",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs" / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "figures")
    parser.add_argument("--format", default="pdf", help="figure file extension")
    args = parser.parse_args()

    configs = {name: DataConfig.from_yaml(args.config_dir / f"{name}.yaml") for name in REGIMES}
    datasets = {name: generate_split(config, SPLIT) for name, config in configs.items()}
    primary = configs["regional_snr"]
    model = SpectralModel.from_config(primary)
    capitalized = SPLIT_LABEL.capitalize()

    def save(fig, relative: str) -> None:
        path = plotting.save_figure(fig, args.out_dir / f"{relative}.{args.format}")
        plt.close(fig)
        print(f"wrote {path.relative_to(args.out_dir)}")

    population = datasets["regional_snr"]
    save(plotting.plot_intrinsic_spectra(model), "data_validation/01_intrinsic_spectra")
    save(
        plotting.plot_intrinsic_population(
            model, population.alpha, population.flux_true, label=capitalized
        ),
        "data_validation/02_intrinsic_population",
    )
    save(plotting.plot_noise_examples(model), "data_validation/03_noise_examples")
    save(
        plotting.plot_regional_noise_examples(model, boundary=primary.region_boundary),
        "data_validation/03b_regional_noise_examples",
    )
    save(
        plotting.plot_noise_distributions(
            model,
            {
                "Spectrum-dependent": datasets["variable_snr"],
                "Wavelength-dependent": datasets["regional_snr"],
            },
            snr_range=primary.snr_range,
            label=capitalized,
        ),
        "data_validation/04_noise_distributions",
    )

    save(
        plotting.plot_analytical_ivar_response(
            model,
            boundary=primary.region_boundary,
            ivar_range=tuple(s**2 for s in primary.snr_range),
        ),
        "analytical/06_ivar_sensitivity",
    )
    for name, regime in REGIMES.items():
        dataset, label = datasets[name], f"{regime}, {SPLIT_LABEL}"
        save(
            plotting.plot_analytical_estimator(model, dataset, label=label),
            f"analytical/05_analytical_estimation_{name}",
        )
        save(
            plotting.plot_analytical_posterior(model, dataset, label=label),
            f"analytical/07_posterior_population_{name}",
        )
        save(
            plotting.plot_pixel_noise_residuals(dataset, label=label),
            f"supplementary/pixel_noise_residuals_{name}",
        )
        save(
            plotting.plot_posterior_pit(model, dataset, label=label),
            f"supplementary/posterior_pit_{name}",
        )


if __name__ == "__main__":
    main()
