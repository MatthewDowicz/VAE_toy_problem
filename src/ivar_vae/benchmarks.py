"""Cached analytical benchmarks for one split of one saved dataset.

The exact posterior does not change during training, so it is computed once here, in
double precision, and reused by every model and every checkpoint. A benchmark also
fixes the things all models must share: the validation subset, the example spectra,
the S/N bins and the inputs of the IVAR-sensitivity test.

    benchmarks/<regime>/<split>/
        oracle.npz              per-spectrum analytical estimates
        metrics.json            reference metrics of the oracle
        example_indices.npy     spectra shown in the reconstruction figure
        subset_indices.npy      spectra used for periodic validation
        snr_bins.npy            effective-S/N bin edges
        sensitivity_inputs.npz  fixed flux and IVAR profiles of the sensitivity test
        sensitivity_oracle.npz  the exact answers for those inputs
        metadata.json           which dataset and evaluation settings this belongs to
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ivar_vae import __version__, analytical, metrics
from ivar_vae.config import DataConfig, EvaluationConfig, to_plain
from ivar_vae.data import (
    Dataset,
    SpectralModel,
    conflicting_line_spectrum,
    dataset_checksum,
    regional_ivar,
)

LOW, MEDIUM, HIGH = range(3)


@dataclass(frozen=True)
class Benchmark:
    """Everything analytical that a model evaluation is compared against."""

    oracle: dict[str, np.ndarray]
    metrics: dict
    example_indices: np.ndarray
    subset_indices: np.ndarray
    snr_bin_edges: np.ndarray
    sensitivity: dict[str, np.ndarray]
    metadata: dict


def _rng(eval_config: EvaluationConfig, stream: str, *extra: int) -> np.random.Generator:
    seed, index = eval_config.stream_seed(stream)
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(index, *extra)))


def build_oracle(
    dataset: Dataset, model: SpectralModel, config: DataConfig, eval_config: EvaluationConfig
) -> dict[str, np.ndarray]:
    """Per-spectrum analytical estimates, in double precision."""
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model, config.alpha_range)
    alpha_bayes = post.mean()
    repeats = eval_config.posterior.population_sampling_repeats
    samples = np.stack([post.sample(_rng(eval_config, "oracle", r)) for r in range(repeats)])
    return {
        "sample_id": dataset.sample_id,
        "alpha_true": dataset.alpha,
        "alpha_mle": post.loc,
        "sigma_mle": post.scale,
        "alpha_cmle": analytical.constrained_mle(post.loc, config.alpha_range),
        "alpha_posterior_mean": alpha_bayes,
        "alpha_posterior_variance": post.var(),
        "alpha_posterior_samples": samples,
        "posterior_pit": post.cdf(dataset.alpha),
        # The posterior-mean spectrum is exact: the family is linear in alpha.
        "flux_posterior_mean": model.flux(alpha_bayes).astype(np.float32),
        "effective_snr": analytical.effective_snr(dataset.ivar, model),
        "snr": dataset.snr,
    }


def reference_metrics(
    oracle: dict[str, np.ndarray],
    model: SpectralModel,
    eval_config: EvaluationConfig,
    alpha_range: tuple[float, float] = (0.0, 1.0),
    indices: np.ndarray | None = None,
) -> dict:
    """Reference values of the oracle on all spectra or on ``indices``.

    These are the numbers a model is compared with: the point-estimate errors of the
    MLE, the constrained MLE and the Bayesian posterior mean, and the population
    statistics of exact posterior samples.
    """
    keep = slice(None) if indices is None else indices
    truth = oracle["alpha_true"][keep]
    estimates = {
        "mle": oracle["alpha_mle"][keep],
        "cmle": oracle["alpha_cmle"][keep],
        "bayes": oracle["alpha_posterior_mean"][keep],
    }
    samples = oracle["alpha_posterior_samples"][:, keep]
    snr_eff = oracle["effective_snr"][keep]
    # A posterior-mean spectrum lies on the family, so its error is all in alpha.
    flux_scale = np.sqrt(np.mean(model.direction**2))

    out = {"n_spectra": int(truth.size)}
    for name, estimate in estimates.items():
        out[f"{name}_alpha_rmse"] = metrics.rmse(estimate - truth)
        out[f"{name}_alpha_bias"] = float(np.mean(estimate - truth))
    out["bayes_flux_rmse"] = flux_scale * out["bayes_alpha_rmse"]

    def population(prefix: str, select: np.ndarray | slice) -> None:
        w1 = [metrics.alpha_w1(draw[select], alpha_range) for draw in samples]
        ratio = [metrics.dispersion_ratio(draw[select], alpha_range) for draw in samples]
        out[f"posterior{prefix}_alpha_w1"] = float(np.mean(w1))
        out[f"posterior{prefix}_dispersion_ratio"] = float(np.mean(ratio))
        out[f"posterior{prefix}_dispersion_ratio_seed_std"] = float(np.std(ratio))
        means = estimates["bayes"][select]
        out[f"posterior_mean{prefix}_alpha_w1"] = metrics.alpha_w1(means, alpha_range)
        out[f"posterior_mean{prefix}_dispersion_ratio"] = metrics.dispersion_ratio(
            means, alpha_range
        )
        out[f"truth{prefix}_alpha_w1"] = metrics.alpha_w1(truth[select], alpha_range)
        out[f"truth{prefix}_dispersion_ratio"] = metrics.dispersion_ratio(
            truth[select], alpha_range
        )

    population("", slice(None))
    if np.all(np.isfinite(snr_eff)):
        category = metrics.snr_category(
            snr_eff, eval_config.snr.low_snr_max, eval_config.snr.medium_snr_max
        )
        for index, label in enumerate(metrics.SNR_CATEGORIES):
            select = category == index
            out[f"n_{label}_snr"] = int(select.sum())
            for name, estimate in estimates.items():
                out[f"{name}_alpha_rmse_{label}_snr"] = (
                    metrics.rmse((estimate - truth)[select]) if select.any() else float("nan")
                )
        if (category == LOW).sum() > 1:
            population("_low_snr", category == LOW)

        edges = np.asarray(eval_config.snr.bin_edges)
        out["by_snr_bin"] = {
            "edges": edges.tolist(),
            "n_spectra": np.bincount(
                metrics.assign_snr_bins(snr_eff, edges), minlength=len(edges) - 1
            ).tolist(),
            **{
                f"{name}_alpha_rmse": metrics.binned_rmse(estimate - truth, snr_eff, edges).tolist()
                for name, estimate in estimates.items()
            },
            "theoretical_mle_alpha_rmse": metrics.binned_rmse(
                oracle["sigma_mle"][keep], snr_eff, edges
            ).tolist(),
        }
    return out


def _regional_weights(dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """IVAR of the two regions of every spectrum (equal when the IVAR is flat)."""
    return dataset.ivar[:, 0], dataset.ivar[:, -1]


def build_sensitivity(
    dataset: Dataset, model: SpectralModel, config: DataConfig, eval_config: EvaluationConfig
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Inputs and exact answers of the IVAR-sensitivity test.

    Three interventions, each holding the flux fixed and changing only the IVAR:

    - ``smooth``: the noiseless conflicting-line profile, with ``w1 / w2`` swept at a
      fixed total. Interpretable, but its flux has none of the pixel noise its IVAR
      describes.
    - ``ensemble``: real noisy spectra from this split, with the ratio of their two
      regional IVAR values changed by modest factors at a fixed total.
    - ``absolute``: the same spectra, with their whole IVAR profile multiplied by a
      common factor.

    Returns the inputs, the oracle answers and a summary of whether each intervention
    stays inside the IVAR range the dataset is drawn from.
    """
    sc = eval_config.sensitivity
    wavelength = model.wavelength
    w_min, w_max = config.ivar_range
    tolerance = 1e-9

    def in_range(ivar: np.ndarray) -> bool:
        return bool(ivar.min() >= w_min * (1 - tolerance) and ivar.max() <= w_max * (1 + tolerance))

    # Smooth conflicting-line profile.
    ratios = np.geomspace(sc.min_ratio, sc.max_ratio, sc.n_ratios)
    smooth_flux = conflicting_line_spectrum(model, sc.alpha_line_1, sc.alpha_line_2, sc.boundary)
    smooth_ivar = regional_ivar(
        wavelength,
        sc.total_ivar * ratios / (1 + ratios),
        sc.total_ivar / (1 + ratios),
        sc.boundary,
    )
    smooth = analytical.posterior(smooth_flux, smooth_ivar, model, config.alpha_range)

    # Ensemble of real noisy spectra whose interventions stay inside the IVAR range.
    w_a, w_b = _regional_weights(dataset)
    factors = np.geomspace(sc.ensemble_min_factor, sc.ensemble_max_factor, sc.n_ensemble_factors)
    scales = np.asarray(sc.absolute_scale_factors, dtype=float)
    widest = max(sc.ensemble_max_factor, scales.max(), 1.0 / scales.min())
    eligible = np.flatnonzero(
        (np.minimum(w_a, w_b) >= widest * w_min * (1 - tolerance))
        & (np.maximum(w_a, w_b) <= w_max / widest * (1 + tolerance))
    )
    n = min(sc.n_ensemble_spectra, len(dataset))
    ensemble_in_range = eligible.size >= n
    pool = eligible if ensemble_in_range else np.arange(len(dataset))
    chosen = np.sort(_rng(eval_config, "sensitivity").choice(pool, size=n, replace=False))

    total = (w_a + w_b)[chosen, None]
    ratio = (w_a / w_b)[chosen, None] * factors[None, :]
    ensemble_ivar = regional_ivar(
        wavelength, total * ratio / (1 + ratio), total / (1 + ratio), sc.boundary
    )
    ensemble_flux = dataset.flux_obs[chosen]
    ensemble = analytical.posterior(
        ensemble_flux[:, None, :], ensemble_ivar, model, config.alpha_range
    )

    absolute_ivar = dataset.ivar[chosen][:, None, :] * scales[None, :, None]
    absolute = analytical.posterior(
        ensemble_flux[:, None, :], absolute_ivar, model, config.alpha_range
    )

    inputs = {
        "smooth_flux": smooth_flux,
        "smooth_ratios": ratios,
        "smooth_ivar": smooth_ivar,
        "ensemble_indices": chosen,
        "ensemble_sample_id": dataset.sample_id[chosen],
        "ensemble_flux": ensemble_flux,
        "ensemble_factors": factors,
        "ensemble_ivar": ensemble_ivar,
        "absolute_scales": scales,
        "absolute_ivar": absolute_ivar,
    }
    oracle = {
        "smooth_alpha_mle": smooth.loc,
        "smooth_alpha_bayes": smooth.mean(),
        "smooth_sigma_mle": smooth.scale,
        "smooth_sigma_post": smooth.std(),
        "ensemble_alpha_mle": ensemble.loc,
        "ensemble_alpha_bayes": ensemble.mean(),
        "ensemble_sigma_post": ensemble.std(),
        "absolute_alpha_bayes": absolute.mean(),
        "absolute_sigma_mle": absolute.scale,
        "absolute_sigma_post": absolute.std(),
    }
    summary = {
        "training_ivar_range": [w_min, w_max],
        "smooth_in_training_ivar_range": in_range(smooth_ivar),
        "ensemble_in_training_ivar_range": bool(ensemble_in_range and in_range(ensemble_ivar)),
        "absolute_in_training_ivar_range": bool(ensemble_in_range and in_range(absolute_ivar)),
        # Only the regional regime trains on IVAR that differs between the two regions.
        "regional_profiles_in_training_distribution": config.noise_regime == "regional",
    }
    return inputs, oracle, summary


def _example_indices(oracle: dict, eval_config: EvaluationConfig, alpha_range) -> np.ndarray:
    """Example spectra spanning S/N; spanning alpha instead where S/N does not vary."""
    try:
        return metrics.select_examples(
            oracle["effective_snr"], oracle["alpha_mle"], eval_config.example_snrs, alpha_range
        )
    except ValueError:
        lo, hi = alpha_range
        targets = lo + (hi - lo) * (np.arange(len(eval_config.example_snrs)) + 0.5) / len(
            eval_config.example_snrs
        )
        return np.array([int(np.argmin(np.abs(oracle["alpha_true"] - t))) for t in targets])


def build_benchmark(
    dataset: Dataset,
    config: DataConfig,
    eval_config: EvaluationConfig,
    split: str,
) -> Benchmark:
    """Compute every analytical reference for one split."""
    if dataset.is_noiseless:
        raise ValueError("a noiseless dataset has no analytical benchmark: the truth is observed")
    model = SpectralModel.from_config(config)
    oracle = build_oracle(dataset, model, config, eval_config)
    size = min(eval_config.validation_subset_size, len(dataset))
    subset = np.sort(_rng(eval_config, "subset").choice(len(dataset), size=size, replace=False))
    inputs, sensitivity_oracle, sensitivity_summary = build_sensitivity(
        dataset, model, config, eval_config
    )
    reference = {
        "full": reference_metrics(oracle, model, eval_config, config.alpha_range),
        "subset": reference_metrics(oracle, model, eval_config, config.alpha_range, subset),
    }
    metadata = {
        "dataset_name": config.name,
        "dataset_version": config.version,
        "data_seed": config.data_seed,
        "split": split,
        "n_spectra": len(dataset),
        "dataset_sha256": dataset_checksum(dataset),
        "evaluation_config": to_plain(eval_config),
        "sensitivity": sensitivity_summary,
        "package_version": __version__,
    }
    return Benchmark(
        oracle=oracle,
        metrics=reference,
        example_indices=_example_indices(oracle, eval_config, config.alpha_range),
        subset_indices=subset,
        snr_bin_edges=np.asarray(eval_config.snr.bin_edges),
        sensitivity={**inputs, **sensitivity_oracle},
        metadata=metadata,
    )


_SENSITIVITY_ORACLE_KEYS = (
    "smooth_alpha_mle",
    "smooth_alpha_bayes",
    "smooth_sigma_mle",
    "smooth_sigma_post",
    "ensemble_alpha_mle",
    "ensemble_alpha_bayes",
    "ensemble_sigma_post",
    "absolute_alpha_bayes",
    "absolute_sigma_mle",
    "absolute_sigma_post",
)


def save_benchmark(benchmark: Benchmark, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "oracle.npz", **benchmark.oracle)
    inputs = {k: v for k, v in benchmark.sensitivity.items() if k not in _SENSITIVITY_ORACLE_KEYS}
    answers = {k: v for k, v in benchmark.sensitivity.items() if k in _SENSITIVITY_ORACLE_KEYS}
    np.savez_compressed(out_dir / "sensitivity_inputs.npz", **inputs)
    np.savez_compressed(out_dir / "sensitivity_oracle.npz", **answers)
    np.save(out_dir / "example_indices.npy", benchmark.example_indices)
    np.save(out_dir / "subset_indices.npy", benchmark.subset_indices)
    np.save(out_dir / "snr_bins.npy", benchmark.snr_bin_edges)
    (out_dir / "metrics.json").write_text(json.dumps(benchmark.metrics, indent=2) + "\n")
    (out_dir / "metadata.json").write_text(json.dumps(benchmark.metadata, indent=2) + "\n")


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def load_benchmark(path: str | Path, dataset: Dataset | None = None) -> Benchmark:
    """Load a benchmark, refusing one that was built from different data.

    When ``dataset`` is given, its sample identifiers and checksum must match those the
    benchmark was built from.
    """
    path = Path(path)
    if not (path / "oracle.npz").is_file():
        raise FileNotFoundError(f"{path} holds no benchmark; run scripts/build_benchmarks.py first")
    benchmark = Benchmark(
        oracle=_load_npz(path / "oracle.npz"),
        metrics=json.loads((path / "metrics.json").read_text()),
        example_indices=np.load(path / "example_indices.npy"),
        subset_indices=np.load(path / "subset_indices.npy"),
        snr_bin_edges=np.load(path / "snr_bins.npy"),
        sensitivity={
            **_load_npz(path / "sensitivity_inputs.npz"),
            **_load_npz(path / "sensitivity_oracle.npz"),
        },
        metadata=json.loads((path / "metadata.json").read_text()),
    )
    if dataset is not None:
        if not np.array_equal(benchmark.oracle["sample_id"], dataset.sample_id):
            raise ValueError(f"{path} was built from different spectra: sample_id does not match")
        checksum = dataset_checksum(dataset)
        if checksum != benchmark.metadata["dataset_sha256"]:
            raise ValueError(
                f"{path} was built from different data: checksum {checksum[:12]} != "
                f"{benchmark.metadata['dataset_sha256'][:12]}"
            )
    return benchmark
