from __future__ import annotations

import equinox as eqx
import jax
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import model_config
from ivar_vae import evaluation, metrics
from ivar_vae.benchmarks import load_benchmark
from ivar_vae.config import EvaluationConfig
from ivar_vae.data import SpectralModel, load_data_config, load_normalization, load_split
from ivar_vae.evaluation import EvaluationResult, Evaluator
from ivar_vae.models import make_model
from ivar_vae.training import load_result, save_result
from test_training import ARCHITECTURE

# Keys that every evaluation with a benchmark must produce, for W&B and the tables.
REQUIRED_KEYS = (
    "reconstruction/decoder_at_mean/flux_rmse",
    "reconstruction/decoder_at_mean/alpha_rmse",
    "reconstruction/posterior_mean/flux_rmse",
    "reconstruction/posterior_mean/alpha_rmse",
    "reconstruction/posterior_mean/alpha_bias",
    "reconstruction/posterior_mean/excess_alpha_mse",
    "reconstruction/posterior_mean/oracle_gap_mse",
    "reconstruction/alpha_rmse_low_snr",
    "reconstruction/alpha_rmse_medium_snr",
    "reconstruction/alpha_rmse_high_snr",
    "population/posterior/alpha_w1",
    "population/posterior/dispersion_ratio",
    "population/posterior/manifold_rmse",
    "population/posterior/out_of_range_fraction",
    "population/posterior/line_flux_sum_rmse",
    "population/prior/alpha_w1",
    "population/prior/dispersion_ratio",
    "population/prior/manifold_rmse",
    "population/prior/out_of_range_fraction",
    "population/prior/line_flux_sum_rmse",
    "sensitivity/alpha_rmse_vs_oracle",
    "sensitivity/response_rmse_vs_oracle",
    "sensitivity/response_amplitude",
    "latent/mean_abs",
    "latent/posterior_std_mean",
    "latent/posterior_std_min",
    "latent/posterior_std_max",
    "latent/kl_per_dimension_0",
    "latent/kl_per_dimension_3",
)
REQUIRED_ORACLE = (
    "mle_alpha_rmse",
    "cmle_alpha_rmse",
    "bayes_alpha_rmse",
    "bayes_flux_rmse",
    "posterior_alpha_w1",
    "posterior_dispersion_ratio",
)


@pytest.fixture(scope="module", autouse=True)
def headless_backend():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def setup(tiny):
    directory = tiny.data("regional_snr")
    dataset = load_split(directory, "val")
    benchmark = load_benchmark(tiny.benchmark("regional_snr"), dataset)
    evaluator = Evaluator(
        dataset,
        load_data_config(directory),
        load_normalization(directory),
        EvaluationConfig.from_yaml(tiny.eval_config),
        benchmark,
        indices=benchmark.subset_indices,
        n_draws=8,
        chunk_size=64,
    )
    return evaluator, benchmark, dataset, directory


def build(name: str, seed: int = 0):
    return make_model(model_config(name), ARCHITECTURE, n_pixels=64, key=jr.PRNGKey(seed))


@pytest.fixture(scope="module")
def results(setup):
    evaluator = setup[0]
    return {
        name: evaluator(build(name))
        for name in ("flux_only", "loss_ivar", "weighted_input", "joint_ivar", "weighted_output")
    }


def test_device_metrics_match_reference(model):
    """The single-precision device versions agree with the double-precision metrics."""
    rng = np.random.default_rng(0)
    flux = model.flux(rng.uniform(-0.2, 1.2, size=20)) + 0.05 * rng.normal(size=(20, 256))
    windows = ((0.0, 0.5), (0.5, 1.0))
    constants = evaluation.spectral_constants(model, windows)
    device_flux = np.asarray(flux, np.float32)
    alpha = evaluation.project_alpha(device_flux, constants)
    np.testing.assert_allclose(alpha, metrics.project_alpha(flux, model), atol=2e-6)
    np.testing.assert_allclose(
        evaluation.manifold_rmse(device_flux, alpha, constants),
        metrics.manifold_rmse(flux, model),
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        evaluation.line_fractions(device_flux, constants),
        metrics.line_flux_fractions(flux, model, windows),
        atol=2e-5,
    )


def test_metric_keys(results):
    for name, result in results.items():
        missing = [key for key in REQUIRED_KEYS if key not in result.metrics]
        assert not missing, (name, missing)
        assert all(key in result.oracle for key in REQUIRED_ORACLE)
        assert all(np.isfinite(value) for value in result.metrics.values()), name
        predicts_ivar = name in ("joint_ivar", "weighted_output")
        assert ("joint/ivar_log_rmse" in result.metrics) == predicts_ivar
        assert ("joint/ivar_relative_error" in result.metrics) == predicts_ivar
        assert ("flux_recovery" in result.details) == (name == "weighted_output")
        flat = result.flat("val")
        assert (
            "val/reconstruction/posterior_mean/alpha_rmse" in flat
            and "oracle/bayes_alpha_rmse" in flat
        )


def test_weighted_output_recovery_diagnostics(results, setup):
    result = results["weighted_output"]
    assert sum(result.details["flux_recovery"]["pixel_count"]) == setup[0].ivar.size
    assert result.predictions["example_ivar_decoder_at_mean"].min() > 0
    for source in ("decoder_at_mean", "posterior", "prior"):
        assert result.metrics[f"recovery/{source}/nonfinite_flux_fraction"] == 0
        assert result.metrics[f"recovery/{source}/min_norm_ivar"] > 0


def test_oracle_references_are_those_of_the_benchmark(setup, results):
    benchmark = setup[1]
    for key in REQUIRED_ORACLE:
        assert results["flux_only"].oracle[key] == pytest.approx(benchmark.metrics["subset"][key])


def test_posterior_aggregation_weights(setup, results):
    """Each population sample holds exactly one draw of every observation."""
    evaluator = setup[0]
    n = len(evaluator.indices)
    predictions = results["weighted_input"].predictions
    assert predictions["alpha_posterior_samples"].shape == (3, n)
    assert predictions["sample_manifold_rmse"].shape == (3, n)
    assert predictions["sample_line_fractions"].shape == (3, n, 2)
    assert predictions["alpha_exact_posterior_samples"].shape == (3, n)
    np.testing.assert_array_equal(predictions["sample_id"], evaluator.sample_id)


def test_posterior_sampling_keys(setup, results):
    """Repeated population samples use independent noise; streams do not overlap."""
    evaluator = setup[0]
    samples = results["weighted_input"].predictions["alpha_posterior_samples"]
    assert not np.allclose(samples[0], samples[1]) and not np.allclose(samples[1], samples[2])
    assert (
        abs(np.corrcoef(samples[0] - samples.mean(axis=0), samples[1] - samples.mean(axis=0))[0, 1])
        < 0.8
    )
    posterior = evaluator._noise("posterior", 0, (200, 4))
    np.testing.assert_array_equal(posterior, evaluator._noise("posterior", 0, (200, 4)))
    for other in (evaluator._noise("posterior", 1, (200, 4)), evaluator._noise("prior", 0, (200, 4)),
                  evaluator._noise("sensitivity", 0, (200, 4))):  # fmt: skip
        assert abs(np.corrcoef(posterior.ravel(), other.ravel())[0, 1]) < 0.15


def test_sensitivity_a_b_flat(results):
    """Models that never receive IVAR cannot respond to it: exactly flat curves."""
    for name in ("flux_only", "loss_ivar"):
        result = results[name]
        assert result.metrics["sensitivity/response_amplitude"] == 0.0
        assert result.metrics["sensitivity/response_gain"] == 0.0
        assert result.metrics["sensitivity/ensemble/response_gain"] == 0.0
        smooth = result.sensitivity["smooth_alpha_vae"]
        np.testing.assert_array_equal(smooth, smooth[0])
        ensemble = result.sensitivity["ensemble_alpha_vae"]
        np.testing.assert_array_equal(ensemble, ensemble[:, :1].repeat(ensemble.shape[1], axis=1))


def test_models_with_ivar_input_can_respond(results):
    for name in ("weighted_input", "joint_ivar"):
        smooth = results[name].sensitivity["smooth_alpha_vae"]
        assert np.ptp(smooth) > 0.0


def test_sensitivity_compares_with_the_exact_posterior(setup, results):
    benchmark = setup[1]
    sensitivity = results["weighted_input"].sensitivity
    np.testing.assert_array_equal(
        sensitivity["smooth_alpha_oracle"], benchmark.sensitivity["smooth_alpha_bayes"]
    )
    np.testing.assert_array_equal(
        sensitivity["ensemble_alpha_oracle"], benchmark.sensitivity["ensemble_alpha_bayes"]
    )
    assert (
        sensitivity["ensemble_alpha_vae"].shape
        == benchmark.sensitivity["ensemble_alpha_bayes"].shape
    )
    assert results["weighted_input"].metrics[
        "sensitivity/absolute/oracle_log_std_slope"
    ] == pytest.approx(-0.5, abs=0.05)


def test_evaluation_no_parameter_changes(setup):
    evaluator = setup[0]
    model = build("input_ivar")
    before = [
        np.array(leaf)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    ]
    first = evaluator(model)
    second = evaluator(model)
    after = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    for a, b in zip(before, after, strict=True):
        np.testing.assert_array_equal(a, b)
    # And an evaluation is deterministic: same model, same draws, same numbers.
    assert first.metrics == second.metrics


def test_matched_draws_across_models(results):
    """A and B start from the same weights, so with matched draws they evaluate identically."""
    a, b = results["flux_only"], results["loss_ivar"]
    np.testing.assert_array_equal(
        a.predictions["alpha_posterior_samples"], b.predictions["alpha_posterior_samples"]
    )
    np.testing.assert_array_equal(a.prior["prior_alpha"], b.prior["prior_alpha"])


def test_snr_bins_cover_every_spectrum(setup, results):
    table = results["weighted_input"].details["by_snr_bin"]
    assert sum(table["n_spectra"]) == len(setup[0].indices)
    assert len(table["posterior_mean_alpha_rmse"]) == len(table["edges"]) - 1
    assert "oracle_bayes_alpha_rmse" in table and "posterior_mean_oracle_gap_mse" in table


def test_predictions_follow_from_the_decoded_spectra(setup, results):
    """Saved per-spectrum quantities are consistent with each other."""
    evaluator = setup[0]
    predictions = results["weighted_input"].predictions
    draws_mean = predictions["alpha_posterior_mean"]
    assert predictions["alpha_posterior_std"].shape == draws_mean.shape
    assert np.all(predictions["alpha_posterior_std"] >= 0)
    assert np.all((predictions["posterior_rank"] >= 0) & (predictions["posterior_rank"] <= 1))
    np.testing.assert_allclose(predictions["alpha_bayes"], evaluator.oracle["alpha_bayes"])
    np.testing.assert_allclose(predictions["line_fractions_true"].sum(axis=1), 1.0, atol=1e-9)
    metrics_ = results["weighted_input"].metrics
    assert metrics_["reconstruction/posterior_mean/alpha_rmse"] == pytest.approx(
        metrics.rmse(draws_mean - predictions["alpha_true"])
    )
    assert metrics_["reconstruction/posterior_mean/oracle_gap_mse"] == pytest.approx(
        metrics.oracle_gap_mse(draws_mean, predictions["alpha_bayes"])
    )


def test_chunking_does_not_change_the_result(setup):
    """Padding the last chunk leaves every prediction unchanged."""
    evaluator, benchmark, dataset, directory = setup
    model = build("weighted_input")
    other = Evaluator(
        dataset, load_data_config(directory), evaluator.normalization, evaluator.eval_config,
        benchmark, indices=benchmark.subset_indices, n_draws=8, chunk_size=50,
    )  # fmt: skip
    a, b = evaluator(model), other(model)
    np.testing.assert_allclose(
        a.predictions["alpha_posterior_mean"],
        b.predictions["alpha_posterior_mean"],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(a.prior["prior_alpha"], b.prior["prior_alpha"], rtol=1e-5, atol=1e-6)


def test_clean_data_evaluation(tiny):
    """Noiseless data has no benchmark: the truth is the reference and nothing is binned by S/N."""
    directory = tiny.data("clean")
    evaluator = Evaluator(
        load_split(directory, "val"), load_data_config(directory), load_normalization(directory),
        EvaluationConfig.from_yaml(tiny.eval_config), None, n_draws=8, chunk_size=64,
    )  # fmt: skip
    result = evaluator(build("flux_only"))
    assert "reconstruction/posterior_mean/alpha_rmse" in result.metrics
    assert not result.sensitivity and not result.oracle
    assert "by_snr_bin" not in result.details
    assert not any("snr" in key or "oracle" in key for key in result.metrics)
    assert all(np.isfinite(value) for value in result.metrics.values())


def test_benchmark_of_other_spectra_is_rejected(tiny):
    directory = tiny.data("regional_snr")
    benchmark = load_benchmark(tiny.benchmark("regional_snr"))
    with pytest.raises(ValueError, match="does not belong"):
        Evaluator(
            load_split(directory, "train"), load_data_config(directory), load_normalization(directory),
            EvaluationConfig.from_yaml(tiny.eval_config), benchmark, indices=np.arange(50), n_draws=8,
        )  # fmt: skip


def test_result_save_load_roundtrip(results, tmp_path):
    for sub in ("metrics", "predictions"):
        (tmp_path / sub).mkdir()
    result = results["joint_ivar"]
    save_result(result, tmp_path, "validation")
    loaded = load_result(tmp_path, "validation")
    assert isinstance(loaded, EvaluationResult)
    assert loaded.metrics == pytest.approx(result.metrics)
    assert loaded.oracle == pytest.approx(result.oracle)
    assert set(loaded.predictions) == set(result.predictions)
    assert set(loaded.prior) == set(result.prior) and set(loaded.sensitivity) == set(
        result.sensitivity
    )
    np.testing.assert_array_equal(
        loaded.predictions["alpha_posterior_samples"], result.predictions["alpha_posterior_samples"]
    )
    assert loaded.details["by_snr_bin"]["n_spectra"] == result.details["by_snr_bin"]["n_spectra"]


def test_figures_of_a_run(results, tmp_path):
    from ivar_vae import plotting

    context = {"model_name": "joint_ivar", "model_id": "E", "dataset_name": "regional_snr",
               "split": "validation", "n_spectra": 96, "seed": 0, "when": "untrained"}  # fmt: skip
    figures = plotting.vae_figures(results["joint_ivar"], context)
    assert list(figures) == ["reconstructions", "alpha_recovery", "error_vs_snr", "alpha_distribution",
                             "line_flux_joint", "ivar_sensitivity"]  # fmt: skip
    for name, fig in figures.items():
        assert "E — Joint IVAR" in fig.get_suptitle() and "validation split" in fig.get_suptitle()
        plotting.save_figure(fig, tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000


def test_spectral_model_of_the_evaluator(setup):
    evaluator = setup[0]
    assert (
        isinstance(evaluator.spectral, SpectralModel) and evaluator.spectral.wavelength.size == 64
    )
