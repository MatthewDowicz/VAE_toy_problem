from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ivar_vae import analytical, metrics
from ivar_vae.data import regional_ivar


def test_alpha_projection_truth(model):
    alpha = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(metrics.project_alpha(model.flux(alpha), model), alpha, atol=1e-13)


def test_alpha_projection_unclipped(model):
    """A decoded spectrum outside the physical range keeps its out-of-range alpha."""
    alpha = np.array([-0.4, 1.3, 2.0])
    np.testing.assert_allclose(metrics.project_alpha(model.flux(alpha), model), alpha, atol=1e-13)


def test_manifold_rmse_truth(model):
    np.testing.assert_allclose(
        metrics.manifold_rmse(model.flux(np.linspace(0, 1, 7)), model), 0.0, atol=1e-13
    )


def test_manifold_rmse_perturbation(model):
    """Structure orthogonal to the family raises the manifold error and leaves alpha alone."""
    rng = np.random.default_rng(0)
    d = model.direction
    bump = rng.normal(size=d.size)
    bump -= d * (bump @ d) / (d @ d)
    flux = model.flux(0.3) + 0.05 * bump
    assert metrics.project_alpha(flux, model) == pytest.approx(0.3, abs=1e-12)
    assert metrics.manifold_rmse(flux, model) == pytest.approx(
        0.05 * np.sqrt(np.mean(bump**2)), rel=1e-10
    )
    # A shift along the family changes alpha and adds no manifold error.
    along = model.flux(0.3) + 0.1 * d
    assert metrics.project_alpha(along, model) == pytest.approx(0.4, abs=1e-12)
    assert metrics.manifold_rmse(along, model) == pytest.approx(0.0, abs=1e-13)


def test_spectral_error_decomposition(model):
    """Total error = (|d|^2 / N) * alpha error^2 + manifold residual^2, exactly."""
    rng = np.random.default_rng(1)
    alpha_true = rng.uniform(size=50)
    decoded = model.flux(alpha_true + 0.1 * rng.normal(size=50)) + 0.03 * rng.normal(size=(50, 256))
    total = metrics.flux_rmse_per_spectrum(decoded, model.flux(alpha_true)) ** 2
    alpha_part = (
        np.mean(model.direction**2) * (metrics.project_alpha(decoded, model) - alpha_true) ** 2
    )
    np.testing.assert_allclose(
        total, alpha_part + metrics.manifold_rmse(decoded, model) ** 2, rtol=1e-10
    )


def test_line_flux_fixed_normalization(model):
    """Line fluxes are divided by a fixed total, so a broken total stays visible."""
    alpha = np.array([0.2, 0.7])
    np.testing.assert_allclose(
        metrics.line_flux_fractions(model.flux(alpha), model),
        np.stack([alpha, 1 - alpha], axis=1),
        atol=1e-12,
    )
    # Lines 20% too strong: the fractions sum to 1.2, where dividing by L1 + L2 would give 1.
    too_strong = model.continuum + 1.2 * (model.flux(alpha) - model.continuum)
    fractions = metrics.line_flux_fractions(too_strong, model)
    np.testing.assert_allclose(fractions.sum(axis=1), 1.2, rtol=1e-12)
    assert metrics.line_flux_sum_rmse(fractions) == pytest.approx(0.2, rel=1e-10)
    assert metrics.line_flux_sum_rmse(metrics.line_flux_fractions(model.flux(alpha), model)) < 1e-12


def test_line_flux_windows(model):
    flux = model.flux(np.array([0.1, 0.9]))
    halves = metrics.line_flux_fractions(flux, model, ((0.0, 0.5), (0.5, 1.0)))
    np.testing.assert_allclose(halves, metrics.line_flux_fractions(flux, model), atol=1e-15)
    masks = model.window_masks(windows=((0.0, 0.5), (0.5, 1.0)))
    np.testing.assert_array_equal(masks.sum(axis=0), 1.0)  # every pixel in exactly one window
    narrow = metrics.line_flux_fractions(flux, model, ((0.175, 0.425), (0.575, 0.825)))
    np.testing.assert_allclose(narrow, halves, atol=1e-5)  # +-5 line widths hold all the flux
    with pytest.raises(ValueError, match="either boundary or windows"):
        model.window_masks(boundary=0.5, windows=((0.0, 0.5), (0.5, 1.0)))


def test_dispersion_ratio():
    uniform = (np.arange(10_000) + 0.5) / 10_000
    assert metrics.dispersion_ratio(uniform) == pytest.approx(1.0, abs=1e-6)
    assert metrics.dispersion_ratio(0.5 + 0.5 * (uniform - 0.5)) == pytest.approx(0.5, abs=1e-6)
    assert metrics.dispersion_ratio(3.0 * uniform, alpha_range=(0.0, 3.0)) == pytest.approx(
        1.0, abs=1e-6
    )


def test_wasserstein_identical():
    sample = np.random.default_rng(0).uniform(size=5000)
    assert stats.wasserstein_distance(sample, sample) == 0.0
    uniform = (np.arange(5000) + 0.5) / 5000
    assert metrics.alpha_w1(uniform) == pytest.approx(0.0, abs=1e-12)
    assert metrics.alpha_w1(uniform + 0.05) == pytest.approx(0.05, abs=1e-9)
    # A finite sample of the true population is close to, but not at, zero.
    assert 0.0 < metrics.alpha_w1(sample) < 0.02


def test_out_of_range_fraction():
    assert metrics.out_of_range_fraction(np.array([-0.1, 0.0, 0.5, 1.0, 1.2])) == pytest.approx(0.4)


def test_effective_snr_constant(model):
    """With flat IVAR the effective S/N is the ordinary continuum S/N."""
    for snr in (1.0, 7.5, 50.0):
        ivar = np.full(256, snr**2)
        assert analytical.effective_snr(ivar, model) == pytest.approx(snr, rel=1e-12)
    # Two regions: the quadratic mean of the two regional values.
    ivar = regional_ivar(model.wavelength, 4.0, 100.0, boundary=0.5)
    assert analytical.effective_snr(ivar, model) == pytest.approx(np.sqrt(52.0), rel=1e-9)


def test_snr_bin_assignment():
    edges = metrics.SNR_BIN_EDGES
    snr = np.array([1.0, 1.2, edges[1], 9.99, 49.9, 50.0])
    index = metrics.assign_snr_bins(snr, edges)
    np.testing.assert_array_equal(index, [0, 0, 1, 5, 9, 9])  # the last bin includes 50
    rng = np.random.default_rng(0)
    values = np.exp(rng.uniform(0, np.log(50), size=5000))
    counts = np.bincount(metrics.assign_snr_bins(values, edges), minlength=10)
    assert counts.sum() == 5000 and counts.min() > 0  # nothing is dropped
    np.testing.assert_array_equal(
        metrics.assign_snr_bins(values, edges), np.digitize(values, edges) - 1
    )
    for bad in (0.5, 51.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            metrics.assign_snr_bins(np.array([2.0, bad]), edges)
    # A value that is one of the edges up to rounding is not rejected.
    assert metrics.assign_snr_bins(np.array([1.0 - 1e-15, 50.0 + 1e-13]), edges).tolist() == [0, 9]


def test_binned_statistics():
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    x = np.array([1.5, 1.6, 3.0, 8.0])
    error = np.array([1.0, 3.0, 2.0, 5.0])
    np.testing.assert_allclose(metrics.binned_rmse(error, x, edges), [np.sqrt(5.0), 2.0, 5.0])
    np.testing.assert_allclose(metrics.binned_statistic(error, x, edges, np.mean), [2.0, 2.0, 5.0])
    assert np.isnan(metrics.binned_rmse(error[:2], x[:2], edges)[1])


def test_snr_category():
    category = metrics.snr_category(np.array([1.0, 2.99, 3.0, 9.99, 10.0, 50.0]))
    np.testing.assert_array_equal(category, [0, 0, 1, 1, 2, 2])
    assert (
        metrics.snr_category(np.array([10.0 * (1 - 1e-15)]))[0] == 2
    )  # constant S/N = 10 is "high"


def test_oracle_gap_and_excess_mse():
    rng = np.random.default_rng(0)
    truth, bayes = rng.uniform(size=1000), rng.uniform(size=1000)
    assert metrics.oracle_gap_mse(bayes, bayes) == 0.0
    assert metrics.excess_mse(bayes, bayes, truth) == 0.0
    estimate = bayes + 0.1
    assert metrics.oracle_gap_mse(estimate, bayes) == pytest.approx(0.01)
    assert metrics.excess_mse(estimate, bayes, truth) == pytest.approx(
        np.mean((estimate - truth) ** 2) - np.mean((bayes - truth) ** 2)
    )


def test_oracle_gap_equals_excess_mse_for_the_exact_posterior(datasets, model):
    """E[(a - truth)^2] = E[(bayes - truth)^2] + E[(a - bayes)^2] for any estimator a of the data."""
    dataset = datasets["variable_snr"]
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    bayes = post.mean()
    gap = metrics.oracle_gap_mse(post.loc, bayes)
    excess = metrics.excess_mse(post.loc, bayes, dataset.alpha)
    assert gap > 0 and excess == pytest.approx(gap, rel=0.1)


def test_interval_coverage():
    rng = np.random.default_rng(0)
    n, k = 20_000, 64
    centre = rng.normal(size=n)
    truth = centre + rng.normal(size=n)
    calibrated = metrics.interval_coverage(centre[:, None] + rng.normal(size=(n, k)), truth, 0.90)
    assert calibrated["expected"] == pytest.approx(57 / 65)
    assert calibrated["coverage"] == pytest.approx(calibrated["expected"], abs=0.01)
    narrow = metrics.interval_coverage(centre[:, None] + 0.3 * rng.normal(size=(n, k)), truth, 0.90)
    wide = metrics.interval_coverage(centre[:, None] + 3.0 * rng.normal(size=(n, k)), truth, 0.90)
    assert narrow["coverage"] < 0.5 < calibrated["coverage"] < wide["coverage"]
    assert metrics.interval_coverage(rng.normal(size=(10, 256)), np.zeros(10), 0.90)[
        "expected"
    ] == pytest.approx(231 / 257)


def test_rank_coverage_helpers():
    assert metrics.expected_interval_coverage(64, 0.90) == pytest.approx(57 / 65)
    assert metrics.expected_interval_coverage(256, 0.90) == pytest.approx(231 / 257)
    ranks = np.array([0.0, 0.04, 0.05, 0.5, 0.95, 0.96, 1.0])
    np.testing.assert_array_equal(
        metrics.rank_covered(ranks, 0.90), [False, False, True, True, True, False, False]
    )


def test_oracle_sensitivity_error_zero():
    oracle = np.linspace(0.2, 0.8, 9)
    same = metrics.sensitivity_metrics(oracle, oracle)
    assert same["alpha_rmse"] == 0.0 and same["response_rmse"] == 0.0
    assert same["response_gain"] == pytest.approx(1.0)
    assert same["response_amplitude"] == same["oracle_amplitude"] == pytest.approx(0.6)


def test_sensitivity_metrics_separate_offset_from_response():
    oracle = np.linspace(0.2, 0.8, 9)
    shifted = metrics.sensitivity_metrics(oracle + 0.1, oracle)
    assert shifted["alpha_rmse"] == pytest.approx(0.1) and shifted[
        "response_rmse"
    ] == pytest.approx(0.0, abs=1e-15)
    flat = metrics.sensitivity_metrics(np.full(9, 0.5), oracle)
    assert flat["response_amplitude"] == 0.0 and flat["response_gain"] == 0.0
    assert flat["response_rmse"] == pytest.approx(np.sqrt(np.mean((oracle - 0.5) ** 2)))
    half = metrics.sensitivity_metrics(0.5 + 0.5 * (oracle - 0.5), oracle)
    assert half["response_gain"] == pytest.approx(0.5)
    ensemble = metrics.sensitivity_metrics(
        np.tile(oracle, (4, 1)) + np.arange(4)[:, None], np.tile(oracle, (4, 1))
    )
    assert ensemble["response_rmse"] == pytest.approx(0.0, abs=1e-12) and ensemble[
        "response_gain"
    ] == pytest.approx(1.0)


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    differences = rng.normal(loc=0.2, scale=1.0, size=4000)
    result = metrics.paired_bootstrap(differences, 500, np.random.default_rng(1))
    assert result["mean"] == pytest.approx(differences.mean())
    assert result["lo"] < result["mean"] < result["hi"]
    assert result["hi"] - result["lo"] == pytest.approx(2 * 1.96 / np.sqrt(4000), rel=0.15)
    again = metrics.paired_bootstrap(differences, 500, np.random.default_rng(1))
    assert again == result


def test_select_examples():
    snr = np.array([1.2, 1.21, 2.5, 6.0, 25.0, 1.19])
    alpha_mle = np.array([0.5, 1.3, 0.4, 0.6, 0.2, -0.1])
    np.testing.assert_array_equal(
        metrics.select_examples(snr, alpha_mle, (1.2, 2.5, 6.0, 25.0)), [1, 2, 3, 4]
    )
    with pytest.raises(ValueError, match="within 5%"):
        metrics.select_examples(snr, alpha_mle, (40.0,))
