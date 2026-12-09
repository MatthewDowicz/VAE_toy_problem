"""Analytical inference of the intrinsic parameter: weighted MLE and exact posterior.

Because the intrinsic spectrum is linear in alpha, ``F_true = b + alpha * d``, and the
noise is Gaussian with known inverse variance ``w``, the likelihood of alpha is exactly
Gaussian. With the uniform population prior the posterior is a truncated Gaussian.

This is the oracle benchmark: it knows the spectral family and the population prior,
both of which a VAE has to learn from the noisy observations. This module has no
dependency on any neural-network code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ivar_vae.data import SpectralModel


def fisher_information(ivar: np.ndarray, model: SpectralModel) -> np.ndarray:
    """Fisher information of alpha, ``sum_i w_i d_i^2``. Shape ``(...)``."""
    return np.sum(ivar * model.direction**2, axis=-1)


def mle_alpha(
    flux_obs: np.ndarray, ivar: np.ndarray, model: SpectralModel
) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained maximum-likelihood estimate of alpha and its standard deviation.

    ``alpha_hat = sum_i w_i d_i (F_obs,i - b_i) / sum_i w_i d_i^2`` and
    ``sigma_alpha = (sum_i w_i d_i^2)^(-1/2)``.
    """
    d = model.direction
    information = fisher_information(ivar, model)
    alpha_hat = np.sum(ivar * d * (flux_obs - model.baseline), axis=-1) / information
    return alpha_hat, 1.0 / np.sqrt(information)


def constrained_mle(
    alpha_hat: np.ndarray, alpha_range: tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    """MLE under the physical constraint: the unconstrained estimate clipped to the range."""
    return np.clip(alpha_hat, *alpha_range)


def effective_snr(ivar: np.ndarray, model: SpectralModel) -> np.ndarray:
    """S/N weighted by how informative each pixel is about alpha.

    ``S_eff = sqrt(sum_i w_i d_i^2 / sum_i d_i^2)`` (times the continuum, so that it
    reduces to the ordinary continuum S/N when IVAR is constant across pixels).
    """
    d2 = model.direction**2
    return model.continuum * np.sqrt(fisher_information(ivar, model) / d2.sum())


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(96)
# Beyond this many standard deviations from its peak a Gaussian holds no mass in doubles.
_REACH = 12.0


def truncated_normal_moments(
    loc: np.ndarray, scale: np.ndarray, lower: float, upper: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of ``Normal(loc, scale^2)`` truncated to ``[lower, upper]``.

    The closed forms in terms of the normal pdf and cdf subtract nearly equal numbers
    when the peak lies far outside the interval, and can return a negative variance.
    This integrates the density numerically instead, in a coordinate that starts at the
    bound nearest the peak, so the moments are accurate for any ``loc``: the variance is
    accumulated around the mean and is never negative.
    """
    loc, scale = np.broadcast_arrays(np.asarray(loc, dtype=float), np.asarray(scale, dtype=float))
    a, b = (lower - loc) / scale, (upper - loc) / scale
    # Mirror the cases whose peak is above the interval, so the peak is never above it.
    flip = b < 0
    a, b = np.where(flip, -b, a), np.where(flip, -a, b)

    tail = a > 0  # the peak is below the interval: the density decays from its lower bound
    with np.errstate(divide="ignore"):
        decay = np.where(tail, np.minimum(_REACH, 50.0 / np.where(tail, a, 1.0)), _REACH)
    lo = np.where(tail, a, np.maximum(a, -_REACH))
    hi = np.where(tail, np.minimum(b, a + decay), np.minimum(b, _REACH))

    t = 0.5 * (hi - lo)[..., None] * (_GAUSS_NODES + 1.0)  # distance above ``lo``
    x = lo[..., None] + t
    peak = np.clip(0.0, a, b)
    weight = _GAUSS_WEIGHTS * np.exp(-0.5 * (x**2 - peak[..., None] ** 2))
    norm = weight.sum(axis=-1)
    mean_t = (weight * t).sum(axis=-1) / norm
    var_t = (weight * (t - mean_t[..., None]) ** 2).sum(axis=-1) / norm

    # Measured from the nearest bound in the tail cases, where loc + scale * a would
    # lose the small distance from the bound to rounding.
    sign = np.where(flip, -1.0, 1.0)
    anchor = np.where(tail, np.where(flip, upper, lower), loc + sign * scale * lo)
    mean = np.clip(anchor + sign * scale * mean_t, lower, upper)
    return mean, scale**2 * var_t


@dataclass(frozen=True)
class AlphaPosterior:
    """Exact posterior ``TruncNormal(loc, scale^2; lower, upper)`` for a batch of spectra.

    ``loc`` and ``scale`` are the unconstrained MLE and its standard deviation.
    """

    loc: np.ndarray
    scale: np.ndarray
    lower: float = 0.0
    upper: float = 1.0

    @property
    def _dist(self):
        a = (self.lower - self.loc) / self.scale
        b = (self.upper - self.loc) / self.scale
        return stats.truncnorm(a, b, loc=self.loc, scale=self.scale)

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance, stable however far the MLE lies outside the range."""
        return truncated_normal_moments(self.loc, self.scale, self.lower, self.upper)

    def mean(self) -> np.ndarray:
        """Posterior mean: the optimal point estimate under squared-error loss."""
        return self.moments()[0]

    def var(self) -> np.ndarray:
        return self.moments()[1]

    def std(self) -> np.ndarray:
        return np.sqrt(self.var())

    def quantile(self, q: np.ndarray | float) -> np.ndarray:
        return self._dist.ppf(q)

    def median(self) -> np.ndarray:
        return self.quantile(0.5)

    def cdf(self, alpha: np.ndarray | float) -> np.ndarray:
        return self._dist.cdf(alpha)

    def pdf(self, alpha: np.ndarray | float) -> np.ndarray:
        return self._dist.pdf(alpha)

    def sample(self, rng: np.random.Generator, n_samples: int | None = None) -> np.ndarray:
        """Draw posterior samples.

        With ``n_samples=None`` returns one draw per spectrum, shaped like ``loc``.
        Otherwise returns ``(n_samples, *loc.shape)``.
        """
        shape = np.shape(self.loc)
        size = shape if n_samples is None else (n_samples, *shape)
        return self._dist.rvs(size=size, random_state=rng)


def posterior(
    flux_obs: np.ndarray,
    ivar: np.ndarray,
    model: SpectralModel,
    alpha_range: tuple[float, float] = (0.0, 1.0),
) -> AlphaPosterior:
    """Exact posterior of alpha under the uniform prior on ``alpha_range``."""
    alpha_hat, sigma_alpha = mle_alpha(flux_obs, ivar, model)
    return AlphaPosterior(alpha_hat, sigma_alpha, *alpha_range)
