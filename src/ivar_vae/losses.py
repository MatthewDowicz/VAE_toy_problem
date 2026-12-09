"""Reconstruction and latent-regularization losses of the InfoVAE.

Every model minimizes::

    L = L_rec + beta_kl * L_KL + lambda_mmd * L_MMD

with the same latent regularization and a model-specific reconstruction term. The
total losses of different models are therefore not directly comparable.

Reductions, which fix the numerical meaning of the coefficients:

- reconstruction terms are means over pixels and over the batch;
- the KL divergence is summed over latent dimensions and averaged over the batch;
- the MMD is a single number for the batch.

The chi-squared term is divided by the mean training IVAR. For constant IVAR it then
equals the MSE exactly, so adding IVAR weighting does not rescale the loss by an
arbitrary constant. It does not make gradient magnitudes or the effective strength of
the regularization equal under heteroscedastic noise.
"""

from __future__ import annotations

import jax.numpy as jnp

from ivar_vae.config import ModelConfig
from ivar_vae.representations import weighted_flux_channels
from ivar_vae.types import DecoderOutput, Normalization, TrainBatch


def mse_loss(flux_pred, flux_obs):
    """Model A: unweighted mean squared error against the observed flux."""
    return jnp.mean((flux_pred - flux_obs) ** 2)


def weighted_chi2_loss(flux_pred, flux_obs, ivar, mean_train_ivar):
    """Models B-E: chi-squared per pixel, divided by the mean training IVAR."""
    residual = flux_pred - flux_obs
    return jnp.mean((ivar / mean_train_ivar) * residual**2)


def observed_chi2(flux_pred, flux_obs, ivar):
    """Unnormalized chi-squared per pixel. A diagnostic, not an objective."""
    return jnp.mean(ivar * (flux_pred - flux_obs) ** 2)


def joint_reconstruction_loss(
    flux_pred, log_norm_ivar_pred, flux_obs, ivar, mean_train_ivar, gamma
):
    """Model E: the weighted flux loss plus ``gamma`` times a log-IVAR loss.

    The flux term is weighted by the known measurement IVAR, never by the predicted
    one. Otherwise the model could lower its flux penalty by predicting a lower IVAR.
    """
    loss_flux = weighted_chi2_loss(flux_pred, flux_obs, ivar, mean_train_ivar)
    log_ivar_target = jnp.log(ivar / mean_train_ivar)
    loss_ivar = jnp.mean((log_norm_ivar_pred - log_ivar_target) ** 2)
    loss = loss_flux + gamma * loss_ivar
    return loss, {
        "flux_loss": loss_flux,
        "ivar_loss": loss_ivar,
        "weighted_ivar_loss": gamma * loss_ivar,
    }


def reconstruction_loss(
    prediction: DecoderOutput,
    batch: TrainBatch,
    model: ModelConfig,
    normalization: Normalization,
):
    """The reconstruction objective of one model, with diagnostics shared by all models.

    Returns ``(loss, metrics)``. ``metrics`` always holds the unweighted MSE, the
    unnormalized chi-squared and the normalized chi-squared against the observed flux,
    whichever of them is being optimized.
    """
    flux, ivar, mean_ivar = batch.flux_obs, batch.ivar, normalization.mean_train_ivar
    metrics = {
        "observed_mse": mse_loss(prediction.flux, flux),
        "observed_chi2": observed_chi2(prediction.flux, flux, ivar),
        "normalized_chi2": weighted_chi2_loss(prediction.flux, flux, ivar, mean_ivar),
    }
    if model.reconstruction_loss == "mse":
        loss = metrics["observed_mse"]
    elif model.reconstruction_loss == "weighted_chi2":
        loss = metrics["normalized_chi2"]
    elif model.reconstruction_loss == "joint":
        loss, joint = joint_reconstruction_loss(
            prediction.flux, prediction.log_norm_ivar, flux, ivar, mean_ivar, model.gamma_ivar
        )
        metrics.update(joint)
    elif model.reconstruction_loss == "weighted_channels":
        target_flux, target_ivar = weighted_flux_channels(
            flux, ivar, mean_ivar, normalization.continuum
        )
        flux_loss = mse_loss(prediction.weighted_flux, target_flux)
        ivar_loss = mse_loss(prediction.norm_ivar, target_ivar)
        weighted_ivar_loss = model.gamma_ivar * ivar_loss
        loss = flux_loss + weighted_ivar_loss
        metrics.update(
            flux_loss=flux_loss, ivar_loss=ivar_loss, weighted_ivar_loss=weighted_ivar_loss
        )
    else:
        raise ValueError(f"unknown reconstruction loss {model.reconstruction_loss!r}")
    return loss, metrics


def kl_per_dimension(mean, logvar):
    """KL of each latent dimension from the standard normal, averaged over the batch."""
    kl = 0.5 * (mean**2 + jnp.exp(logvar) - 1.0 - logvar)
    return jnp.mean(kl.reshape(-1, kl.shape[-1]), axis=0)


def kl_divergence(mean, logvar):
    """``KL[N(mean, diag(exp(logvar))) || N(0, I)]``: summed over dimensions, batch mean."""
    return jnp.sum(kl_per_dimension(mean, logvar))


def rbf_kernel(x, y, bandwidth):
    """``k(x, y) = exp(-|x - y|^2 / (2 bandwidth^2))`` for every pair, shape ``(n, m)``."""
    x2 = jnp.sum(x * x, axis=1, keepdims=True)
    y2 = jnp.sum(y * y, axis=1, keepdims=True)
    distance2 = jnp.maximum(x2 + y2.T - 2.0 * (x @ y.T), 0.0)
    return jnp.exp(-distance2 / (2.0 * bandwidth**2))


def mmd(x, y, bandwidth: float = 2.0, estimator: str = "biased"):
    """Squared maximum mean discrepancy between two samples, with an RBF kernel.

    ``biased`` averages each kernel matrix over all pairs, including a sample with
    itself; it is non-negative. ``unbiased`` leaves those self-pairs out, and can be
    slightly negative for two samples of the same distribution.
    """
    kxx, kyy, kxy = (
        rbf_kernel(x, x, bandwidth),
        rbf_kernel(y, y, bandwidth),
        rbf_kernel(x, y, bandwidth),
    )
    if estimator == "biased":
        return jnp.mean(kxx) + jnp.mean(kyy) - 2.0 * jnp.mean(kxy)
    if estimator == "unbiased":
        n, m = x.shape[0], y.shape[0]
        sum_xx = (jnp.sum(kxx) - jnp.trace(kxx)) / (n * (n - 1))
        sum_yy = (jnp.sum(kyy) - jnp.trace(kyy)) / (m * (m - 1))
        return sum_xx + sum_yy - 2.0 * jnp.mean(kxy)
    raise ValueError(f"unknown MMD estimator {estimator!r}")
