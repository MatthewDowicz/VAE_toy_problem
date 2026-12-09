"""Numerical validation of a dataset and its analytical benchmark.

Every check here must pass before a network is trained. The same checks back the
command-line report (``scripts/validate_data.py``) and the investigation notebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, stats

from ivar_vae import analytical
from ivar_vae.config import DataConfig
from ivar_vae.data import Dataset, SpectralModel
from ivar_vae.metrics import (
    SNR_BIN_EDGES,
    alpha_w1,
    dispersion_ratio,
    variance_decomposition,
)

# Two-sided tolerance, in standard errors, for moments of a finite sample.
N_SIGMA = 4.0
# Minimum Kolmogorov-Smirnov p-value.
MIN_P = 1e-3
# Spectra below this effective S/N form the low-S/N subset.
LOW_SNR = 3.0
# Independent seeds for the exact-posterior draws used in the population checks.
POSTERIOR_SEEDS = (0, 1, 2, 3, 4)
# A subset needs at least this many spectra before distribution tests are run on it.
MIN_SUBSET = 200


@dataclass(frozen=True)
class Check:
    """One validation result. ``ok`` is always True for values that are only reported."""

    name: str
    value: float
    ok: bool
    expected: str

    def __post_init__(self) -> None:
        # NumPy scalars arrive from the comparisons; store plain Python types.
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "ok", bool(self.ok))


def _moment(name: str, value: float, target: float, standard_error: float) -> Check:
    tolerance = N_SIGMA * standard_error
    return Check(
        name, float(value), abs(value - target) < tolerance, f"{target:g} +/- {tolerance:.1e}"
    )


def _p_value(name: str, p: float) -> Check:
    return Check(name, float(p), p > MIN_P, f"> {MIN_P:g}")


def _correlation(name: str, x: np.ndarray, y: np.ndarray) -> Check:
    # Under independence the rank correlation is ~N(0, 1/N).
    rho = stats.spearmanr(x, y).statistic
    tolerance = N_SIGMA / np.sqrt(x.size)
    return Check(name, float(rho), abs(rho) < tolerance, f"0 +/- {tolerance:.1e}")


def _support(name: str, values: np.ndarray, alpha_range: tuple[float, float]) -> Check:
    inside = bool(np.all((values >= alpha_range[0]) & (values <= alpha_range[1])))
    return Check(name, float(inside), inside, "all inside")


def _reported(name: str, value: float) -> Check:
    return Check(name, float(value), True, "reported")


def _uniform_variance_error(n: int, alpha_range: tuple[float, float]) -> float:
    """Standard error of the sample variance of ``n`` uniform draws."""
    width = alpha_range[1] - alpha_range[0]
    # Var(s^2) ~ (mu_4 - sigma^4) / n, with mu_4 = width^4 / 80 and sigma^2 = width^2 / 12.
    return width**2 * np.sqrt((1 / 80 - 1 / 144) / n)


def posterior_normalization_error(post: analytical.AlphaPosterior, n_grid: int = 4001) -> float:
    """Largest ``|integral of the posterior density - 1|`` over a batch of spectra.

    Each posterior is integrated on its own grid, covering the part of the prior range
    within 8 standard deviations of the likelihood peak, so narrow posteriors are resolved.
    """
    lo = np.clip(post.loc - 8.0 * post.scale, post.lower, post.upper)
    hi = np.clip(post.loc + 8.0 * post.scale, post.lower, post.upper)
    # A likelihood peaking far outside the range leaves no overlap; integrate the full range.
    degenerate = hi - lo < 1e-12
    lo, hi = np.where(degenerate, post.lower, lo), np.where(degenerate, post.upper, hi)
    grid = lo + (hi - lo) * np.linspace(0.0, 1.0, n_grid)[:, None]
    return float(np.abs(integrate.trapezoid(post.pdf(grid), grid, axis=0) - 1.0).max())


def validate_split(dataset: Dataset, model: SpectralModel, config: DataConfig) -> list[Check]:
    """Run every applicable check on one split and return the results in order."""
    n = len(dataset)
    alpha, alpha_range = dataset.alpha, config.alpha_range
    lower, upper = alpha_range
    prior_variance = (upper - lower) ** 2 / 12.0
    checks = []

    # Intrinsic population.
    checks.append(
        _moment("alpha mean", alpha.mean(), 0.5 * (lower + upper), np.sqrt(prior_variance / n))
    )
    checks.append(
        _moment(
            "alpha variance", alpha.var(), prior_variance, _uniform_variance_error(n, alpha_range)
        )
    )
    checks.append(
        _p_value(
            "alpha ~ uniform (KS p)",
            stats.kstest(alpha, "uniform", args=(lower, upper - lower)).pvalue,
        )
    )
    total = model.line_fluxes(dataset.flux_true).sum(axis=1)
    deviation = np.abs(total / model.total_line_flux - 1.0).max()
    checks.append(
        Check("line-flux conservation (max rel. dev.)", deviation, deviation < 1e-10, "< 1e-10")
    )

    if config.noise_regime == "clean":
        identical = np.array_equal(dataset.flux_obs, dataset.flux_true)
        checks.append(Check("flux_obs == flux_true", float(identical), identical, "identical"))
        return checks

    # Injected pixel noise against the stored IVAR.
    z = np.sqrt(dataset.ivar) * (dataset.flux_obs - dataset.flux_true)
    checks.append(_moment("pixel residual mean", z.mean(), 0.0, 1.0 / np.sqrt(z.size)))
    checks.append(_moment("pixel residual variance", z.var(), 1.0, np.sqrt(2.0 / z.size)))
    index = np.digitize(np.sqrt(dataset.ivar), SNR_BIN_EDGES) - 1
    worst_mean = worst_std = 0.0
    for k in np.unique(index):
        in_bin = z[index == k]
        worst_mean = max(worst_mean, abs(in_bin.mean()) * np.sqrt(in_bin.size))
        worst_std = max(worst_std, abs(in_bin.std() - 1.0) * np.sqrt(2.0 * in_bin.size))
    checks.append(
        Check(
            "pixel residual mean by S/N bin (worst, in std. errors)",
            worst_mean,
            worst_mean < N_SIGMA,
            f"< {N_SIGMA:g}",
        )
    )
    checks.append(
        Check(
            "pixel residual std by S/N bin (worst, in std. errors)",
            worst_std,
            worst_std < N_SIGMA,
            f"< {N_SIGMA:g}",
        )
    )

    # Independence of the intrinsic parameter and the noise level.
    if config.snr_distribution == "log_uniform":
        regions = dataset.snr.T
        for k, snr in enumerate(regions, start=1):
            suffix = f"_{k}" if len(regions) > 1 else ""
            checks.append(_correlation(f"Spearman(alpha, S{suffix})", alpha, snr))
        if len(regions) == 2:
            checks.append(
                _correlation("Spearman(alpha, w_1 / w_2)", alpha, regions[0] / regions[1])
            )
            checks.append(_correlation("Spearman(S_1, S_2)", regions[0], regions[1]))

    # Maximum-likelihood estimate.
    alpha_mle, sigma_mle = analytical.mle_alpha(dataset.flux_obs, dataset.ivar, model)
    alpha_cmle = analytical.constrained_mle(alpha_mle, alpha_range)
    residual = (alpha_mle - alpha) / sigma_mle
    checks.append(_moment("MLE residual mean", residual.mean(), 0.0, 1.0 / np.sqrt(n)))
    checks.append(_moment("MLE residual variance", residual.var(), 1.0, np.sqrt(2.0 / n)))
    checks.append(_p_value("MLE residuals ~ N(0, 1) (KS p)", stats.kstest(residual, "norm").pvalue))
    # Each squared error is sigma_MLE^2 times a chi-squared variable with one degree of freedom.
    mse_ratio = np.sum((alpha_mle - alpha) ** 2) / np.sum(sigma_mle**2)
    mse_error = np.sqrt(2.0 * np.sum(sigma_mle**4)) / np.sum(sigma_mle**2)
    checks.append(_moment("MLE empirical MSE / theoretical MSE", mse_ratio, 1.0, mse_error))
    checks.append(_support("constrained MLE inside the prior range", alpha_cmle, alpha_range))

    # Exact posterior.
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model, alpha_range)
    alpha_bayes, post_var = post.mean(), post.var()
    snr_eff = analytical.effective_snr(dataset.ivar, model)
    low = snr_eff < LOW_SNR
    has_low = low.sum() >= MIN_SUBSET
    checks.append(_support("posterior means inside the prior range", alpha_bayes, alpha_range))

    spread = np.argsort(snr_eff)[np.linspace(0, n - 1, min(n, 200)).astype(int)]
    error = posterior_normalization_error(
        analytical.AlphaPosterior(post.loc[spread], post.scale[spread], lower, upper)
    )
    checks.append(
        Check("posterior normalization (max |integral - 1|)", error, error < 1e-4, "< 1e-4")
    )

    pit = post.cdf(alpha)
    checks.append(_p_value("posterior PIT ~ uniform (KS p)", stats.kstest(pit, "uniform").pvalue))
    if has_low:
        checks.append(
            _p_value(
                "posterior PIT ~ uniform, low S/N (KS p)",
                stats.kstest(pit[low], "uniform").pvalue,
            )
        )

    # Population recovery from one posterior draw per spectrum, over independent seeds.
    samples = np.stack([post.sample(np.random.default_rng(seed)) for seed in POSTERIOR_SEEDS])
    checks.append(_support("posterior samples inside the prior range", samples, alpha_range))
    w1 = np.mean([alpha_w1(draw, alpha_range) for draw in samples])
    checks.append(Check("posterior-sample W1 to population (seed mean)", w1, w1 < 0.01, "< 0.01"))
    ratios = np.array([dispersion_ratio(draw, alpha_range) for draw in samples])
    checks.append(
        Check(
            "posterior-sample dispersion ratio (seed mean)",
            ratios.mean(),
            abs(ratios.mean() - 1.0) < 0.02,
            "1 +/- 0.02",
        )
    )
    checks.append(_reported("posterior-sample dispersion ratio (seed std)", ratios.std()))
    checks.append(
        _reported("posterior-mean dispersion ratio", dispersion_ratio(alpha_bayes, alpha_range))
    )
    if has_low:
        low_ratios = [dispersion_ratio(draw[low], alpha_range) for draw in samples]
        checks.append(
            _reported("posterior-sample dispersion ratio, low S/N (seed mean)", np.mean(low_ratios))
        )
        checks.append(
            _reported(
                "posterior-mean dispersion ratio, low S/N",
                dispersion_ratio(alpha_bayes[low], alpha_range),
            )
        )

    # Law of total variance: between-posterior plus within-posterior variance.
    total_variance = variance_decomposition(alpha_bayes, post_var)["total"]
    checks.append(
        _moment(
            "law of total variance: between + within",
            total_variance,
            prior_variance,
            _uniform_variance_error(n, alpha_range),
        )
    )
    if has_low:
        low_total = variance_decomposition(alpha_bayes[low], post_var[low])["total"]
        checks.append(
            _moment(
                "law of total variance, low S/N: between + within",
                low_total,
                prior_variance,
                _uniform_variance_error(int(low.sum()), alpha_range),
            )
        )

    # Point-estimate benchmarks.
    def rmse(estimate: np.ndarray) -> float:
        return float(np.sqrt(np.mean((estimate - alpha) ** 2)))

    checks.append(_reported("alpha RMSE: unconstrained MLE", rmse(alpha_mle)))
    checks.append(
        Check(
            "alpha RMSE: constrained MLE",
            rmse(alpha_cmle),
            rmse(alpha_cmle) <= rmse(alpha_mle),
            "<= unconstrained",
        )
    )
    checks.append(
        Check(
            "alpha RMSE: Bayesian posterior mean",
            rmse(alpha_bayes),
            rmse(alpha_bayes) <= rmse(alpha_cmle),
            "<= constrained",
        )
    )
    return checks
