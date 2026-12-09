from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from conftest import NOISY_REGIMES
from ivar_vae import analytical
from ivar_vae.data import conflicting_line_spectrum, regional_ivar
from ivar_vae.metrics import (
    SNR_BIN_EDGES,
    alpha_w1,
    binned_rmse,
    dispersion_ratio,
    variance_decomposition,
)
from ivar_vae.validation import posterior_normalization_error


def test_mle_is_exact_on_noiseless_spectra(model):
    alpha = np.linspace(-0.2, 1.2, 15)
    ivar = np.random.default_rng(0).uniform(1.0, 100.0, size=(15, 256))
    alpha_hat, _ = analytical.mle_alpha(model.flux(alpha), ivar, model)
    np.testing.assert_allclose(alpha_hat, alpha, rtol=0, atol=1e-12)


def test_mle_minimises_chi2(datasets, model):
    """The closed form agrees with a direct numerical minimisation of chi-squared."""
    dataset = datasets["regional_snr"]
    flux, ivar = dataset.flux_obs[:5], dataset.ivar[:5]
    alpha_hat, sigma_alpha = analytical.mle_alpha(flux, ivar, model)
    grid = np.linspace(-1.0, 2.0, 30_001)
    for j in range(5):
        chi2 = np.sum(ivar[j] * (flux[j] - model.flux(grid)) ** 2, axis=-1)
        assert grid[np.argmin(chi2)] == pytest.approx(alpha_hat[j], abs=1e-4)
        # Delta chi2 = 1 one standard deviation from the minimum.
        shifted = np.sum(ivar[j] * (flux[j] - model.flux(alpha_hat[j] + sigma_alpha[j])) ** 2)
        best = np.sum(ivar[j] * (flux[j] - model.flux(alpha_hat[j])) ** 2)
        assert shifted - best == pytest.approx(1.0, rel=1e-9)


def test_sigma_alpha_matches_the_plan(model):
    """sigma_alpha = 0.2104 at continuum S/N = 1 for the 256-pixel model."""
    _, sigma_alpha = analytical.mle_alpha(model.flux(0.5), np.ones(256), model)
    assert sigma_alpha == pytest.approx(0.2104, abs=5e-5)


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_standardized_mle_residuals_are_unit_normal(datasets, model, name):
    dataset = datasets[name]
    alpha_hat, sigma_alpha = analytical.mle_alpha(dataset.flux_obs, dataset.ivar, model)
    residual = (alpha_hat - dataset.alpha) / sigma_alpha
    n = residual.size
    assert abs(residual.mean()) < 4.0 / np.sqrt(n)
    assert abs(residual.var() - 1.0) < 4.0 * np.sqrt(2.0 / n)
    assert stats.kstest(residual, "norm").pvalue > 1e-3


def test_constrained_mle_clips_to_the_physical_range():
    np.testing.assert_array_equal(
        analytical.constrained_mle(np.array([-0.3, 0.4, 1.7])), [0.0, 0.4, 1.0]
    )


@pytest.mark.parametrize("name", ["constant_snr", "variable_snr"])
def test_effective_snr_reduces_to_continuum_snr(datasets, model, name):
    dataset = datasets[name]
    np.testing.assert_allclose(
        analytical.effective_snr(dataset.ivar, model), dataset.snr[:, 0], rtol=1e-12
    )


def test_posterior_matches_brute_force_integration(datasets, model):
    """Mean, variance and normalisation agree with likelihood x prior on a grid."""
    dataset = datasets["regional_snr"]
    order = np.argsort(analytical.effective_snr(dataset.ivar, model))
    chosen = order[[0, 5, len(order) // 2, -1]]  # spans the lowest to the highest S/N
    flux, ivar = dataset.flux_obs[chosen], dataset.ivar[chosen]
    post = analytical.posterior(flux, ivar, model)
    mean, var = post.mean(), post.var()

    grid = np.linspace(0.0, 1.0, 200_001)
    for j in range(len(chosen)):
        chi2 = np.array([np.sum(ivar[j] * (flux[j] - model.flux(a)) ** 2) for a in grid[::200]])
        # Likelihood on the coarse grid checks the Gaussian form; moments use the fine grid.
        log_like = -0.5 * (chi2 - chi2.min())
        gaussian = -0.5 * ((grid[::200] - post.loc[j]) / post.scale[j]) ** 2
        np.testing.assert_allclose(
            log_like - log_like.max(), gaussian - gaussian.max(), rtol=0, atol=1e-6
        )
        density = np.exp(-0.5 * ((grid - post.loc[j]) / post.scale[j]) ** 2)
        norm = integrate.trapezoid(density, grid)
        brute_mean = integrate.trapezoid(grid * density, grid) / norm
        brute_var = integrate.trapezoid((grid - brute_mean) ** 2 * density, grid) / norm
        assert mean[j] == pytest.approx(brute_mean, abs=1e-6)
        assert var[j] == pytest.approx(brute_var, rel=1e-4)
        assert integrate.trapezoid(post.pdf(grid[:, None])[:, j], grid) == pytest.approx(
            1.0, abs=1e-4
        )


def test_posterior_respects_the_prior_support(datasets, model):
    dataset = datasets["variable_snr"]
    post = analytical.posterior(dataset.flux_obs[:2000], dataset.ivar[:2000], model)
    samples = post.sample(np.random.default_rng(0), n_samples=4)
    assert samples.shape == (4, 2000)
    assert samples.min() >= 0.0 and samples.max() <= 1.0
    mean, median = post.mean(), post.median()
    assert np.all((mean > 0) & (mean < 1)) and np.all((median > 0) & (median < 1))
    assert np.all(np.isfinite(post.std()))


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_posterior_mean_is_never_worse_than_the_mle(datasets, model, name):
    dataset = datasets[name]
    alpha_hat, _ = analytical.mle_alpha(dataset.flux_obs, dataset.ivar, model)
    bayes = analytical.posterior(dataset.flux_obs, dataset.ivar, model).mean()

    def mse(estimate):
        return np.mean((estimate - dataset.alpha) ** 2)

    assert mse(bayes) <= mse(analytical.constrained_mle(alpha_hat)) <= mse(alpha_hat)
    assert abs(np.mean(bayes - dataset.alpha)) < 5e-3


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_posterior_is_calibrated(datasets, model, name):
    """The true alpha falls at a uniformly distributed quantile of its posterior."""
    dataset = datasets[name]
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    assert stats.kstest(post.cdf(dataset.alpha), "uniform").pvalue > 1e-3


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_posterior_samples_recover_the_population(datasets, model, name):
    """One exact-posterior draw per observation reproduces the uniform alpha population."""
    dataset = datasets[name]
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    samples = post.sample(np.random.default_rng(1))
    assert stats.kstest(samples, "uniform").pvalue > 1e-3
    assert alpha_w1(samples) < 0.01
    assert dispersion_ratio(samples) == pytest.approx(1.0, abs=0.02)


def test_posterior_means_are_narrower_than_the_population(datasets, model):
    """Var(alpha) = Var(E[alpha | F]) + E[Var(alpha | F)], so the means under-disperse."""
    dataset = datasets["variable_snr"]
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    mean = post.mean()
    assert dispersion_ratio(mean) < dispersion_ratio(dataset.alpha)
    assert mean.var() + post.var().mean() == pytest.approx(dataset.alpha.var(), rel=0.02)


def test_ivar_sensitivity_of_the_conflicting_spectrum(model):
    """With symmetric templates the MLE is the IVAR-weighted mean of the two line values."""
    flux = conflicting_line_spectrum(model, 0.8, 0.2, boundary=0.5)
    ratio = np.array([1 / 25, 1.0, 25.0])
    w1, w2 = 26 * ratio / (1 + ratio), 26 / (1 + ratio)
    ivar = regional_ivar(model.wavelength, w1, w2, boundary=0.5)
    alpha_hat, sigma_alpha = analytical.mle_alpha(flux, ivar, model)
    np.testing.assert_allclose(alpha_hat, (0.8 * w1 + 0.2 * w2) / 26, rtol=0, atol=1e-9)
    # Holding w1 + w2 fixed keeps the information about alpha fixed.
    np.testing.assert_allclose(sigma_alpha, sigma_alpha[0], rtol=1e-9)
    # The MLE depends on the ratio alone; the posterior mean also on the total.
    alpha_low, _ = analytical.mle_alpha(flux, ivar / 13.0, model)
    np.testing.assert_allclose(alpha_low, alpha_hat, rtol=0, atol=1e-9)
    bayes = analytical.posterior(flux, ivar, model).mean()
    bayes_low = analytical.posterior(flux, ivar / 13.0, model).mean()
    assert abs(bayes_low[0] - 0.5) < abs(bayes[0] - 0.5)


def test_alpha_w1_and_dispersion_of_known_distributions():
    uniform = (np.arange(10_000) + 0.5) / 10_000
    assert alpha_w1(uniform) == pytest.approx(0.0, abs=1e-12)
    assert dispersion_ratio(uniform) == pytest.approx(1.0, abs=1e-6)
    assert alpha_w1(uniform + 0.1) == pytest.approx(0.1, abs=1e-9)
    assert dispersion_ratio(0.5 * uniform) == pytest.approx(0.5, abs=1e-6)


def test_binned_rmse():
    error = np.array([1.0, 3.0, 2.0, 5.0])
    x = np.array([0.5, 0.6, 1.5, 2.5])
    out = binned_rmse(error, x, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(out[:3], [np.sqrt(5.0), 2.0, 5.0])
    assert np.isnan(out[3])


def test_fixed_snr_bins_span_the_training_range(datasets, model):
    np.testing.assert_allclose(SNR_BIN_EDGES[[0, -1]], [1.0, 50.0])
    np.testing.assert_allclose(np.diff(np.log(SNR_BIN_EDGES)), np.log(50.0) / 10)
    # Every spectrum falls in a bin: effective S/N cannot leave the sampled S/N range.
    for name in ("variable_snr", "regional_snr"):
        snr_eff = analytical.effective_snr(datasets[name].ivar, model)
        assert snr_eff.min() >= SNR_BIN_EDGES[0] and snr_eff.max() < SNR_BIN_EDGES[-1]


def test_effective_snr_of_two_regions(datasets, model):
    """With symmetric lines, S_eff^2 is the mean of the two regional S/N squared."""
    dataset = datasets["regional_snr"]
    expected = np.sqrt(np.mean(dataset.snr**2, axis=1))
    np.testing.assert_allclose(analytical.effective_snr(dataset.ivar, model), expected, rtol=1e-9)


@pytest.mark.parametrize("name", ["variable_snr", "regional_snr"])
def test_law_of_total_variance_holds_at_low_snr(datasets, model, name):
    """Selecting on the noise level alone leaves the alpha population unchanged."""
    dataset = datasets[name]
    low = analytical.effective_snr(dataset.ivar, model) < 3.0
    post = analytical.posterior(dataset.flux_obs[low], dataset.ivar[low], model)
    terms = variance_decomposition(post.mean(), post.var())
    assert terms["total"] == pytest.approx(terms["between"] + terms["within"])
    assert terms["within"] > 0.05 * terms["total"]  # the posterior width is not negligible here
    assert terms["total"] == pytest.approx(1 / 12, rel=0.06)


def test_posterior_density_integrates_to_one(datasets, model):
    dataset = datasets["regional_snr"]
    order = np.argsort(analytical.effective_snr(dataset.ivar, model))
    chosen = order[np.linspace(0, len(order) - 1, 100).astype(int)]
    post = analytical.posterior(dataset.flux_obs[chosen], dataset.ivar[chosen], model)
    assert posterior_normalization_error(post) < 1e-4


# --------------------------------------------------------------------------------------
# Scaling, sampling and numerical stability
# --------------------------------------------------------------------------------------


def test_mle_noiseless_limit(model):
    """With noiseless flux the MLE is exact for any finite positive weights."""
    alpha = np.array([0.0, 0.37, 1.0])
    for ivar in (np.ones(256), np.random.default_rng(3).uniform(1.0, 2500.0, size=256)):
        np.testing.assert_allclose(
            analytical.mle_alpha(model.flux(alpha), ivar, model)[0], alpha, atol=1e-12
        )


def test_mle_global_ivar_scaling(datasets, model):
    """Multiplying all IVAR by a constant leaves the MLE and rescales its uncertainty."""
    dataset = datasets["regional_snr"]
    flux, ivar = dataset.flux_obs[:500], dataset.ivar[:500]
    alpha_hat, sigma = analytical.mle_alpha(flux, ivar, model)
    scaled_hat, scaled_sigma = analytical.mle_alpha(flux, 7.0 * ivar, model)
    np.testing.assert_allclose(scaled_hat, alpha_hat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scaled_sigma, sigma / np.sqrt(7.0), rtol=1e-12)


def test_mle_variance(model):
    """The scatter of the MLE over noise realizations matches its analytical variance."""
    rng = np.random.default_rng(0)
    ivar = regional_ivar(model.wavelength, 9.0, 100.0, boundary=0.5)
    flux = model.flux(0.42) + rng.standard_normal((6000, 256)) / np.sqrt(ivar)
    alpha_hat, sigma = analytical.mle_alpha(flux, ivar, model)
    assert alpha_hat.mean() == pytest.approx(0.42, abs=4 * sigma / np.sqrt(6000))
    assert alpha_hat.var() == pytest.approx(sigma**2, rel=4 * np.sqrt(2 / 6000))


def test_cmle_bounds(datasets, model):
    dataset = datasets["variable_snr"]
    alpha_hat, _ = analytical.mle_alpha(dataset.flux_obs, dataset.ivar, model)
    constrained = analytical.constrained_mle(alpha_hat)
    assert (
        alpha_hat.min() < 0.0 and alpha_hat.max() > 1.0
    )  # the unconstrained estimate does leave the range
    assert constrained.min() == 0.0 and constrained.max() == 1.0
    inside = (alpha_hat >= 0) & (alpha_hat <= 1)
    np.testing.assert_array_equal(constrained[inside], alpha_hat[inside])


def test_posterior_moments_match_scipy_where_it_is_reliable():
    rng = np.random.default_rng(0)
    loc = rng.uniform(-0.2, 1.2, size=400)
    scale = np.exp(rng.uniform(np.log(0.004), np.log(0.25), size=400))
    mean, var = analytical.truncated_normal_moments(loc, scale, 0.0, 1.0)
    reference = stats.truncnorm((0.0 - loc) / scale, (1.0 - loc) / scale, loc=loc, scale=scale)
    np.testing.assert_allclose(mean, reference.mean(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(var, reference.var(), rtol=1e-4)


def test_posterior_boundary_stability():
    """Finite, in range and non-negative however far the MLE lies outside the prior bounds."""
    loc = np.array([-300.0, -5.0, -0.5, -0.01, 0.0, 0.5, 1.0, 1.01, 1.5, 6.0, 301.0])
    for scale in (0.0042, 0.05, 0.21):
        post = analytical.AlphaPosterior(loc, np.full_like(loc, scale))
        mean, var = post.moments()
        samples = post.sample(np.random.default_rng(0), n_samples=20)
        for values in (mean, var, post.std(), samples, post.cdf(0.5), post.median()):
            assert np.all(np.isfinite(values))
        assert np.all((mean >= 0) & (mean <= 1)) and np.all((samples >= 0) & (samples <= 1))
        assert np.all(var > 0)
        assert np.all(np.diff(mean) >= 0)  # the posterior mean increases with the MLE
        # Mirror symmetry about the centre of the prior range.
        np.testing.assert_allclose(mean + mean[::-1], 1.0, atol=1e-12)
        np.testing.assert_allclose(var, var[::-1], rtol=1e-9)
        # Far outside, the posterior is an exponential pile-up against the nearer bound.
        a = (0.0 - loc[:2]) / scale
        np.testing.assert_allclose(mean[:2], scale * (1 / a - 2 / a**3), rtol=1e-3)
        np.testing.assert_allclose(var[:2], scale**2 * (1 / a**2 - 6 / a**4), rtol=1e-3)


def test_posterior_sampling():
    """Moments of posterior samples agree with the exact moments, truncated or not."""
    loc = np.array([0.5, 0.02, 1.14, -0.3, 0.9])
    scale = np.array([0.01, 0.05, 0.18, 0.2, 0.4])
    post = analytical.AlphaPosterior(loc, scale)
    n = 40_000
    samples = post.sample(np.random.default_rng(1), n_samples=n)
    mean, var = post.moments()
    assert samples.shape == (n, 5)
    assert np.all(np.abs(samples.mean(axis=0) - mean) < 5 * np.sqrt(var / n))
    np.testing.assert_allclose(samples.var(axis=0), var, rtol=0.05)
    # One draw per spectrum, the form used for the population benchmark.
    assert post.sample(np.random.default_rng(1)).shape == (5,)
