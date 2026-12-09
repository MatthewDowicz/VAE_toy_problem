from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ivar_vae import analytical, metrics
from ivar_vae.benchmarks import build_benchmark, load_benchmark, reference_metrics
from ivar_vae.config import EvaluationConfig
from ivar_vae.data import SpectralModel, generate_split, load_data_config, load_split


@pytest.fixture(scope="module")
def loaded(tiny):
    directory = tiny.data("regional_snr")
    dataset = load_split(directory, "val")
    config = load_data_config(directory)
    return load_benchmark(tiny.benchmark("regional_snr"), dataset), dataset, config


def test_benchmark_files(tiny):
    expected = {"oracle.npz", "metrics.json", "example_indices.npy", "subset_indices.npy", "snr_bins.npy",
                "sensitivity_inputs.npz", "sensitivity_oracle.npz", "metadata.json"}  # fmt: skip
    assert {path.name for path in tiny.benchmark("regional_snr").iterdir()} == expected


def test_oracle_matches_the_analytical_posterior(loaded):
    benchmark, dataset, config = loaded
    model = SpectralModel.from_config(config)
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    oracle = benchmark.oracle
    np.testing.assert_array_equal(oracle["sample_id"], dataset.sample_id)
    np.testing.assert_allclose(oracle["alpha_mle"], post.loc)
    np.testing.assert_allclose(oracle["alpha_posterior_mean"], post.mean())
    np.testing.assert_allclose(oracle["alpha_posterior_variance"], post.var())
    np.testing.assert_allclose(oracle["alpha_cmle"], np.clip(post.loc, 0, 1))
    assert oracle["alpha_posterior_samples"].shape == (3, len(dataset))
    assert (
        oracle["alpha_posterior_samples"].min() >= 0
        and oracle["alpha_posterior_samples"].max() <= 1
    )
    # The posterior-mean spectrum is the family member at the posterior-mean alpha.
    np.testing.assert_allclose(
        oracle["flux_posterior_mean"], model.flux(oracle["alpha_posterior_mean"]), atol=1e-6
    )


def test_reference_metrics(loaded, tiny):
    benchmark, dataset, config = loaded
    model = SpectralModel.from_config(config)
    eval_config = EvaluationConfig.from_yaml(tiny.eval_config)
    full = benchmark.metrics["full"]
    truth, bayes = dataset.alpha, benchmark.oracle["alpha_posterior_mean"]
    assert full["bayes_alpha_rmse"] == pytest.approx(metrics.rmse(bayes - truth))
    assert full["bayes_alpha_rmse"] <= full["cmle_alpha_rmse"] <= full["mle_alpha_rmse"]
    # The spectral error of the posterior-mean reconstruction, measured directly.
    assert full["bayes_flux_rmse"] == pytest.approx(
        metrics.rmse(model.flux(bayes) - dataset.flux_true), rel=1e-9
    )
    assert sum(full["by_snr_bin"]["n_spectra"]) == len(dataset)
    assert full["n_low_snr"] + full["n_medium_snr"] + full["n_high_snr"] == len(dataset)
    subset = reference_metrics(
        benchmark.oracle, model, eval_config, config.alpha_range, benchmark.subset_indices
    )
    assert subset["bayes_alpha_rmse"] == pytest.approx(
        benchmark.metrics["subset"]["bayes_alpha_rmse"]
    )
    assert subset["n_spectra"] == 96


def test_subset_and_examples_are_fixed(loaded, tiny):
    benchmark, dataset, config = loaded
    again = build_benchmark(dataset, config, EvaluationConfig.from_yaml(tiny.eval_config), "val")
    np.testing.assert_array_equal(again.subset_indices, benchmark.subset_indices)
    np.testing.assert_array_equal(again.example_indices, benchmark.example_indices)
    np.testing.assert_array_equal(
        again.oracle["alpha_posterior_samples"], benchmark.oracle["alpha_posterior_samples"]
    )
    assert np.unique(benchmark.subset_indices).size == 96 and benchmark.subset_indices.max() < len(
        dataset
    )
    other = build_benchmark(
        dataset, config, replace(EvaluationConfig.from_yaml(tiny.eval_config), seed=8), "val"
    )
    assert not np.array_equal(other.subset_indices, benchmark.subset_indices)


def test_sensitivity_inputs(loaded):
    benchmark, dataset, config = loaded
    s, flags = benchmark.sensitivity, benchmark.metadata["sensitivity"]
    lo, hi = config.ivar_range
    assert flags["training_ivar_range"] == [lo, hi] == [1.0, 2500.0]
    assert flags["smooth_in_training_ivar_range"] and flags["ensemble_in_training_ivar_range"]
    assert (
        flags["absolute_in_training_ivar_range"]
        and flags["regional_profiles_in_training_distribution"]
    )
    for key in ("smooth_ivar", "ensemble_ivar", "absolute_ivar"):
        assert s[key].min() >= lo * (1 - 1e-9) and s[key].max() <= hi * (1 + 1e-9)
    # The sweep holds the total regional IVAR fixed and is centred on equal weights.
    ratios = s["smooth_ratios"]
    centre = len(ratios) // 2
    assert ratios[centre] == pytest.approx(1.0) and ratios[0] * ratios[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(s["smooth_ivar"][:, 0] + s["smooth_ivar"][:, -1], 26.0)
    assert s["smooth_alpha_mle"][centre] == pytest.approx(0.5, abs=1e-9)
    np.testing.assert_allclose(
        s["smooth_alpha_mle"], (0.8 * ratios + 0.2) / (1 + ratios), atol=1e-9
    )
    # The ensemble keeps each spectrum's flux and total IVAR, and its middle factor is no change.
    chosen = s["ensemble_indices"]
    np.testing.assert_array_equal(s["ensemble_flux"], dataset.flux_obs[chosen])
    middle = len(s["ensemble_factors"]) // 2
    assert s["ensemble_factors"][middle] == pytest.approx(1.0)
    np.testing.assert_allclose(s["ensemble_ivar"][:, middle], dataset.ivar[chosen], rtol=1e-12)
    total = dataset.ivar[chosen][:, 0] + dataset.ivar[chosen][:, -1]
    held = s["ensemble_ivar"][..., 0] + s["ensemble_ivar"][..., -1]
    np.testing.assert_allclose(held, np.broadcast_to(total[:, None], held.shape), rtol=1e-12)
    np.testing.assert_allclose(
        s["ensemble_alpha_bayes"][:, middle], benchmark.oracle["alpha_posterior_mean"][chosen]
    )
    # Scaling all IVAR by c leaves the MLE unchanged and narrows the likelihood by sqrt(c).
    scales = s["absolute_scales"]
    rescaled = s["absolute_sigma_mle"] * np.sqrt(scales)[None, :]
    unchanged = s["absolute_sigma_mle"][:, [list(scales).index(1.0)]]
    np.testing.assert_allclose(rescaled, np.broadcast_to(unchanged, rescaled.shape), rtol=1e-12)


def test_constant_dataset_flags_regional_profiles_as_out_of_distribution(tiny):
    benchmark = load_benchmark(tiny.benchmark("constant_snr"))
    flags = benchmark.metadata["sensitivity"]
    assert not flags["regional_profiles_in_training_distribution"]
    assert not flags["ensemble_in_training_ivar_range"]
    assert len(benchmark.example_indices) == 4  # falls back to examples spread in alpha


def test_benchmark_of_different_data_is_rejected(tiny, loaded):
    _, dataset, config = loaded
    path = tiny.benchmark("regional_snr")
    with pytest.raises(ValueError, match="sample_id"):
        load_benchmark(path, load_split(tiny.data("regional_snr"), "train"))
    reseeded = generate_split(replace(config, data_seed=config.data_seed + 1), "val")
    with pytest.raises(ValueError, match="checksum"):
        load_benchmark(path, reseeded)
    with pytest.raises(FileNotFoundError):
        load_benchmark(path.parent / "missing")


def test_noiseless_data_has_no_benchmark(tiny):
    directory = tiny.data("clean")
    with pytest.raises(ValueError, match="noiseless"):
        build_benchmark(
            load_split(directory, "val"), load_data_config(directory), EvaluationConfig(), "val"
        )
