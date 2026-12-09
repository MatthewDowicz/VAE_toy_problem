"""Scientific metrics, defined identically for the analytical oracle and every model.

Everything here is plain NumPy in double precision and knows nothing about neural
networks: a function takes spectra or parameter estimates and returns numbers. The
same functions score the oracle, the five VAEs and the true population.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ivar_vae.data import SpectralModel

# --------------------------------------------------------------------------------------
# Point estimates of individual spectra
# --------------------------------------------------------------------------------------


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def project_alpha(flux: np.ndarray, model: SpectralModel) -> np.ndarray:
    """Intrinsic parameter of a decoded spectrum: its projection onto the known family.

    ``alpha = d . (F - b) / d . d`` for ``F`` of shape ``(..., n_pixels)``. The result is
    deliberately not clipped to the physical range: a decoded spectrum that allocates
    line flux outside it is a model failure the evaluation should expose. IVAR is not
    used, because a decoded spectrum stands for intrinsic flux, not another noisy
    observation.
    """
    d = model.direction
    return np.sum((np.asarray(flux, dtype=float) - model.baseline) * d, axis=-1) / np.sum(d**2)


def manifold_rmse(flux: np.ndarray, model: SpectralModel) -> np.ndarray:
    """Per-spectrum RMS distance from the intrinsic family, shape ``(...)``.

    The residual left after removing the best-fitting member of the family. It measures
    wrong spectral structure (spurious features, leftover noise), as opposed to a wrong
    value of alpha.
    """
    flux = np.asarray(flux, dtype=float)
    alpha = project_alpha(flux, model)
    residual = flux - model.baseline - alpha[..., None] * model.direction
    return np.sqrt(np.mean(residual**2, axis=-1))


def flux_rmse_per_spectrum(flux: np.ndarray, flux_true: np.ndarray) -> np.ndarray:
    """Per-spectrum RMS error against the noiseless spectrum, shape ``(...)``."""
    return np.sqrt(np.mean((np.asarray(flux, dtype=float) - flux_true) ** 2, axis=-1))


def excess_mse(alpha_hat: np.ndarray, alpha_bayes: np.ndarray, alpha_true: np.ndarray) -> float:
    """MSE of an estimator minus that of the Bayesian posterior mean.

    Non-negative in expectation; a finite sample can make it slightly negative.
    """
    return float(np.mean((alpha_hat - alpha_true) ** 2) - np.mean((alpha_bayes - alpha_true) ** 2))


def oracle_gap_mse(alpha_hat: np.ndarray, alpha_bayes: np.ndarray) -> float:
    """Mean squared distance between an estimator and the Bayesian posterior mean.

    Because the posterior mean is optimal under squared error,
    ``E[(a_hat - a)^2] = E[(a_bayes - a)^2] + E[(a_hat - a_bayes)^2]``, so this equals the
    excess MSE in expectation while being non-negative in every sample. It measures how
    much statistically available information an estimator fails to use.
    """
    return float(np.mean((alpha_hat - alpha_bayes) ** 2))


# --------------------------------------------------------------------------------------
# Populations of spectra
# --------------------------------------------------------------------------------------


def alpha_w1(alpha: np.ndarray, alpha_range: tuple[float, float] = (0.0, 1.0)) -> float:
    """Wasserstein-1 distance between a sample of alpha and the uniform population."""
    lo, hi = alpha_range
    alpha = np.ravel(alpha)
    # Midpoint quantiles of the uniform population, one per sample.
    reference = lo + (hi - lo) * (np.arange(alpha.size) + 0.5) / alpha.size
    return float(stats.wasserstein_distance(alpha, reference))


def dispersion_ratio(alpha: np.ndarray, alpha_range: tuple[float, float] = (0.0, 1.0)) -> float:
    """Sample standard deviation over that of the uniform population (ideal value 1)."""
    lo, hi = alpha_range
    return float(np.std(alpha) / ((hi - lo) / np.sqrt(12.0)))


def out_of_range_fraction(
    alpha: np.ndarray, alpha_range: tuple[float, float] = (0.0, 1.0)
) -> float:
    """Fraction of values outside the physically allowed range."""
    lo, hi = alpha_range
    alpha = np.asarray(alpha)
    return float(np.mean((alpha < lo) | (alpha > hi)))


def variance_decomposition(posterior_mean: np.ndarray, posterior_var: np.ndarray) -> dict:
    """The two terms of the law of total variance and their sum.

    ``Var(alpha) = Var(E[alpha | F, w]) + E[Var(alpha | F, w)]``: the variance between
    posterior means plus the mean variance within posteriors.
    """
    between = float(np.var(posterior_mean))
    within = float(np.mean(posterior_var))
    return {"between": between, "within": within, "total": between + within}


def line_flux_fractions(
    flux: np.ndarray,
    model: SpectralModel,
    windows: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> np.ndarray:
    """Integrated line fluxes over the fixed theoretical total, shape ``(..., 2)``.

    The two fluxes are measured from ``flux`` itself and divided by the same fixed
    number, ``A * sqrt(2 pi) * s``. They are never divided by their own sum, which would
    enforce flux conservation by construction and hide a model that breaks it.
    """
    return model.line_fluxes(flux, windows=windows) / model.total_line_flux


def line_flux_sum_rmse(fractions: np.ndarray) -> float:
    """RMS departure of ``l1 + l2`` from 1: the flux-conservation error."""
    return rmse(np.sum(fractions, axis=-1) - 1.0)


# --------------------------------------------------------------------------------------
# Binning by measurement quality
# --------------------------------------------------------------------------------------

# Relative tolerance for values that sit on a bin or category boundary.
_EDGE_TOLERANCE = 1e-9


def snr_bin_edges(snr_range: tuple[float, float] = (1.0, 50.0), n_bins: int = 10) -> np.ndarray:
    """Logarithmically spaced effective-S/N bin edges spanning the training range."""
    return np.geomspace(*snr_range, n_bins + 1)


# The fixed bins every RMSE-against-S/N comparison uses, for the oracle and for each model.
SNR_BIN_EDGES = snr_bin_edges()


def assign_snr_bins(snr: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of every value. The last bin includes its upper edge.

    Raises rather than dropping anything: a value outside ``edges`` is an error.
    """
    snr = np.asarray(snr, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if not np.all(np.isfinite(snr)):
        raise ValueError("cannot bin non-finite S/N values")
    lo, hi = edges[0] * (1 - _EDGE_TOLERANCE), edges[-1] * (1 + _EDGE_TOLERANCE)
    outside = (snr < lo) | (snr > hi)
    if np.any(outside):
        raise ValueError(
            f"{int(outside.sum())} S/N values lie outside the bins [{edges[0]:g}, {edges[-1]:g}]: "
            f"range {snr.min():g} to {snr.max():g}"
        )
    # The nudge sends a value that sits on an edge up to rounding into the upper bin.
    index = np.digitize(snr * (1 + _EDGE_TOLERANCE), edges) - 1
    return np.clip(index, 0, len(edges) - 2)


def binned_rmse(error: np.ndarray, x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """RMSE of ``error`` within each bin of ``x``; NaN where a bin is empty."""
    return binned_statistic(np.square(error), x, edges, lambda v: np.sqrt(np.mean(v)))


def binned_statistic(values: np.ndarray, x: np.ndarray, edges: np.ndarray, func) -> np.ndarray:
    """``func`` of the ``values`` falling in each bin of ``x``; NaN where a bin is empty."""
    index = assign_snr_bins(x, edges)
    values = np.asarray(values)
    out = np.full(len(edges) - 1, np.nan)
    for k in range(len(edges) - 1):
        in_bin = index == k
        if in_bin.any():
            out[k] = func(values[in_bin])
    return out


SNR_CATEGORIES = ("low", "medium", "high")


def snr_category(snr: np.ndarray, low_max: float = 3.0, medium_max: float = 10.0) -> np.ndarray:
    """0 (low: S < low_max), 1 (medium) or 2 (high: S >= medium_max) for every value."""
    snr = np.asarray(snr, dtype=float)
    return np.digitize(snr * (1 + _EDGE_TOLERANCE), [low_max, medium_max])


# --------------------------------------------------------------------------------------
# Posterior calibration from samples
# --------------------------------------------------------------------------------------


def interval_coverage(draws: np.ndarray, truth: np.ndarray, level: float = 0.90) -> dict:
    """Coverage of central credible intervals built from posterior draws.

    ``draws`` has shape ``(N, K)``: K draws for each of N observations. The truth is
    counted as covered when the fraction of draws below it lies in the central ``level``
    interval. With a finite K even a perfectly calibrated posterior does not reach
    ``level`` exactly; ``expected`` is the coverage it would reach, so compare with that.
    """
    draws = np.asarray(draws)
    below = np.mean(draws < np.asarray(truth)[..., None], axis=-1)
    return {
        "coverage": float(np.mean(rank_covered(below, level))),
        "expected": expected_interval_coverage(draws.shape[-1], level),
        "level": level,
    }


def rank_covered(rank: np.ndarray, level: float = 0.90) -> np.ndarray:
    """Whether the truth lies in the central ``level`` interval, from its posterior rank.

    ``rank`` is the fraction of posterior draws below the truth.
    """
    tail = 0.5 * (1.0 - level)
    rank = np.asarray(rank)
    return (rank >= tail - 1e-12) & (rank <= 1.0 - tail + 1e-12)


def expected_interval_coverage(n_draws: int, level: float = 0.90) -> float:
    """Coverage a perfectly calibrated posterior reaches with ``n_draws`` draws.

    Calibration makes the rank of the truth among the draws uniform on 0, 1, ..., K, and
    only a whole number of those ranks can fall inside the interval.
    """
    return float(np.mean(rank_covered(np.arange(n_draws + 1) / n_draws, level)))


# --------------------------------------------------------------------------------------
# Response to IVAR
# --------------------------------------------------------------------------------------


def sensitivity_metrics(
    alpha_model: np.ndarray, alpha_oracle: np.ndarray, centre: int | None = None
) -> dict:
    """How well a model's inferred alpha follows the oracle as only the IVAR changes.

    Both arrays have shape ``(..., K)`` over K IVAR settings in increasing order of
    ``w1 / w2``; ``centre`` is the index of the unchanged or 1:1 setting (the middle one
    by default). The response is the change relative to that setting.

    - ``alpha_rmse``: RMS difference of the curves, which mixes a baseline offset with
      the response to IVAR;
    - ``response_rmse``: RMS difference of the centred responses, which removes the
      offset and isolates how the inference moves with IVAR;
    - ``response_amplitude``: alpha at the largest ratio minus alpha at the smallest,
      averaged over leading axes, with ``oracle_amplitude`` for comparison;
    - ``response_gain``: least-squares slope of the model response on the oracle
      response, 1 for a correct response and 0 for a flat one.
    """
    alpha_model = np.asarray(alpha_model, dtype=float)
    alpha_oracle = np.asarray(alpha_oracle, dtype=float)
    if centre is None:
        centre = alpha_model.shape[-1] // 2
    response_model = alpha_model - alpha_model[..., centre : centre + 1]
    response_oracle = alpha_oracle - alpha_oracle[..., centre : centre + 1]
    denominator = float(np.sum(response_oracle**2))
    return {
        "alpha_rmse": rmse(alpha_model - alpha_oracle),
        "response_rmse": rmse(response_model - response_oracle),
        "response_amplitude": float(np.mean(alpha_model[..., -1] - alpha_model[..., 0])),
        "oracle_amplitude": float(np.mean(alpha_oracle[..., -1] - alpha_oracle[..., 0])),
        "response_gain": float(np.sum(response_model * response_oracle) / denominator)
        if denominator > 0
        else float("nan"),
    }


# --------------------------------------------------------------------------------------
# Statistical uncertainty
# --------------------------------------------------------------------------------------


def paired_bootstrap(
    values: np.ndarray, n_resamples: int, rng: np.random.Generator, level: float = 0.95
) -> dict:
    """Bootstrap confidence interval for the mean of per-observation values.

    For a paired comparison pass the per-observation differences: resampling whole
    observations keeps each one's results under both models together.
    """
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    means = np.empty(n_resamples)
    # In blocks, to bound memory for large n.
    block = max(1, min(n_resamples, 20_000_000 // max(n, 1)))
    for start in range(0, n_resamples, block):
        count = min(block, n_resamples - start)
        index = rng.integers(0, n, size=(count, n))
        means[start : start + count] = values[index].mean(axis=1)
    tail = 0.5 * (1.0 - level)
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "level": level}


# --------------------------------------------------------------------------------------
# Fixed example observations
# --------------------------------------------------------------------------------------


def select_examples(
    snr_eff: np.ndarray,
    alpha_mle: np.ndarray,
    targets: tuple[float, ...],
    alpha_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """One example spectrum near each target effective S/N.

    The first is chosen on purpose as the spectrum within 5% of its target whose MLE
    lies furthest outside the prior range, to show the effect of the bounds; the others
    are the first spectrum within 5% of their target.
    """
    lower, upper = alpha_range
    examples = []
    for k, target in enumerate(targets):
        near = np.flatnonzero(np.abs(np.log(snr_eff / target)) < 0.05)
        if near.size == 0:
            raise ValueError(f"no spectrum has an effective S/N within 5% of {target:g}")
        excursion = np.maximum(lower - alpha_mle[near], alpha_mle[near] - upper)
        examples.append(near[np.argmax(excursion)] if k == 0 else near[0])
    return np.array(examples)
