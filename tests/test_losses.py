from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from conftest import model_config
from ivar_vae import losses
from ivar_vae.config import MODEL_NAMES, ArchitectureConfig, RegularizationConfig
from ivar_vae.models import make_model
from ivar_vae.training import Objective, loss_fn
from ivar_vae.types import DecoderOutput, Normalization, TrainBatch

N = 32


@pytest.fixture
def batch():
    rng = np.random.default_rng(0)
    flux = (1.0 + rng.normal(size=(6, N))).astype(np.float32)
    pred = (flux + 0.3 * rng.normal(size=(6, N))).astype(np.float32)
    ivar = rng.uniform(1.0, 2500.0, size=(6, N)).astype(np.float32)
    return jnp.asarray(pred), jnp.asarray(flux), jnp.asarray(ivar)


def test_mse_zero_residual(batch):
    _, flux, _ = batch
    assert float(losses.mse_loss(flux, flux)) == 0.0


def test_chi2_zero_residual(batch):
    _, flux, ivar = batch
    assert float(losses.weighted_chi2_loss(flux, flux, ivar, 300.0)) == 0.0
    assert float(losses.observed_chi2(flux, flux, ivar)) == 0.0


def test_constant_ivar_loss_equivalence(batch):
    """With constant IVAR the normalized chi-squared is the MSE."""
    pred, flux, _ = batch
    ivar = jnp.full_like(flux, 100.0)
    assert float(losses.weighted_chi2_loss(pred, flux, ivar, 100.0)) == pytest.approx(
        float(losses.mse_loss(pred, flux)), rel=1e-6
    )


def test_constant_ivar_gradient_equivalence(batch):
    pred, flux, _ = batch
    ivar = jnp.full_like(flux, 100.0)
    grad_mse = jax.grad(losses.mse_loss)(pred, flux)
    grad_chi2 = jax.grad(losses.weighted_chi2_loss)(pred, flux, ivar, 100.0)
    np.testing.assert_allclose(grad_chi2, grad_mse, rtol=1e-6, atol=1e-9)


def test_ivar_weighting(batch):
    """The same residual costs more where the measurement is more precise."""
    pred, flux, ivar = batch
    low = losses.weighted_chi2_loss(pred, flux, ivar, 300.0)
    high = losses.weighted_chi2_loss(pred, flux, 4.0 * ivar, 300.0)
    assert float(high) == pytest.approx(4.0 * float(low), rel=1e-5)
    residual = jnp.ones((1, 2))
    weights = jnp.array([[1.0, 9.0]])
    per_pixel = jax.grad(lambda r: losses.weighted_chi2_loss(r, jnp.zeros_like(r), weights, 1.0))(
        residual
    )
    assert float(per_pixel[0, 1]) == pytest.approx(9.0 * float(per_pixel[0, 0]))


def test_global_ivar_normalization(batch):
    """Rescaling IVAR together with its normalization constant changes nothing."""
    pred, flux, ivar = batch
    reference = losses.weighted_chi2_loss(pred, flux, ivar, 300.0)
    rescaled = losses.weighted_chi2_loss(pred, flux, 7.0 * ivar, 7.0 * 300.0)
    assert float(rescaled) == pytest.approx(float(reference), rel=1e-5)


def test_joint_loss_zero_ivar_error(batch):
    pred, flux, ivar = batch
    _, parts = losses.joint_reconstruction_loss(
        pred, jnp.log(ivar / 300.0), flux, ivar, 300.0, 1e-3
    )
    assert float(parts["ivar_loss"]) == pytest.approx(0.0, abs=1e-10)


def test_joint_loss_gamma_zero(batch):
    """Without the IVAR term, Model E's objective is Model D's."""
    pred, flux, ivar = batch
    loss, _ = losses.joint_reconstruction_loss(pred, jnp.zeros_like(flux), flux, ivar, 300.0, 0.0)
    assert float(loss) == pytest.approx(float(losses.weighted_chi2_loss(pred, flux, ivar, 300.0)))


def test_joint_loss_uses_observed_ivar(batch):
    """Predicting a lower IVAR cannot lower the flux penalty."""
    pred, flux, ivar = batch
    target = jnp.log(ivar / 300.0)
    _, honest = losses.joint_reconstruction_loss(pred, target, flux, ivar, 300.0, 1e-3)
    _, cheating = losses.joint_reconstruction_loss(pred, target - 5.0, flux, ivar, 300.0, 1e-3)
    assert float(cheating["flux_loss"]) == float(honest["flux_loss"])
    assert float(cheating["ivar_loss"]) == pytest.approx(25.0, rel=1e-5)
    # The gradient of the flux term with respect to the predicted IVAR is exactly zero.
    grad = jax.grad(
        lambda log_ivar: losses.joint_reconstruction_loss(pred, log_ivar, flux, ivar, 300.0, 0.0)[0]
    )(target)
    assert float(jnp.max(jnp.abs(grad))) == 0.0


def test_kl_standard_normal():
    assert float(losses.kl_divergence(jnp.zeros((5, 4)), jnp.zeros((5, 4)))) == 0.0


def test_kl_matches_reference():
    mean = jnp.array([[1.0, 0.0], [0.0, 0.0]])
    logvar = jnp.array([[0.0, np.log(4.0)], [0.0, 0.0]])
    first = 0.5 * 1.0 + 0.5 * (4.0 - 1.0 - np.log(4.0))
    assert float(losses.kl_divergence(mean, logvar)) == pytest.approx(0.5 * first, rel=1e-6)
    np.testing.assert_allclose(
        losses.kl_per_dimension(mean, logvar), [0.25, 0.25 * (3.0 - np.log(4.0))], rtol=1e-6
    )


def test_kl_reduction_convention():
    """Summed over latent dimensions, averaged over the batch."""
    key = jr.PRNGKey(0)
    mean, logvar = jr.normal(key, (8, 4)), 0.3 * jr.normal(jr.fold_in(key, 1), (8, 4))
    base = float(losses.kl_divergence(mean, logvar))
    wider = losses.kl_divergence(jnp.tile(mean, (1, 2)), jnp.tile(logvar, (1, 2)))
    longer = losses.kl_divergence(jnp.tile(mean, (2, 1)), jnp.tile(logvar, (2, 1)))
    assert float(wider) == pytest.approx(2.0 * base, rel=1e-6)
    assert float(longer) == pytest.approx(base, rel=1e-6)


def test_rbf_kernel_convention():
    x = jnp.array([[0.0, 0.0], [3.0, 4.0]])
    kernel = losses.rbf_kernel(x, x, bandwidth=2.0)
    np.testing.assert_allclose(jnp.diag(kernel), 1.0)
    assert float(kernel[0, 1]) == pytest.approx(np.exp(-25.0 / 8.0), rel=1e-6)


@pytest.mark.parametrize("estimator", ["biased", "unbiased"])
def test_mmd_symmetry(estimator):
    x = jr.normal(jr.PRNGKey(0), (64, 4))
    y = 0.5 + jr.normal(jr.PRNGKey(1), (64, 4))
    forward, backward = losses.mmd(x, y, 2.0, estimator), losses.mmd(y, x, 2.0, estimator)
    assert float(forward) == pytest.approx(float(backward), rel=1e-5)


def test_mmd_identical_distribution():
    """Small, but not exactly zero, for two independent samples of one distribution."""
    x = jr.normal(jr.PRNGKey(0), (512, 4))
    y = jr.normal(jr.PRNGKey(1), (512, 4))
    same = float(losses.mmd(x, y, 2.0, "biased"))
    shifted = float(losses.mmd(x, y + 1.5, 2.0, "biased"))
    assert 0.0 <= same < 0.01
    assert shifted > 20.0 * same
    # The unbiased estimator scatters around zero and may be slightly negative.
    assert abs(float(losses.mmd(x, y, 2.0, "unbiased"))) < 0.005
    assert float(losses.mmd(x, x, 2.0, "biased")) == pytest.approx(0.0, abs=1e-6)


def test_unknown_mmd_estimator_is_rejected():
    x = jnp.zeros((4, 2))
    with pytest.raises(ValueError, match="unknown MMD estimator"):
        losses.mmd(x, x, 2.0, "median")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_reconstruction_objective_of_each_model(batch, name):
    pred, flux, ivar = batch
    config = model_config(name)
    normalization = Normalization(mean_train_ivar=300.0)
    mse = float(losses.mse_loss(pred, flux))
    chi2 = float(losses.weighted_chi2_loss(pred, flux, ivar, 300.0))
    w = ivar / 300.0
    prediction = DecoderOutput(pred, jnp.log(w) + 0.1 if config.predicts_ivar else None)
    expected = {
        "mse": mse,
        "weighted_chi2": chi2,
    }
    if name == "joint_ivar":
        expected["joint"] = chi2 + config.gamma_ivar * 0.01
    if name == "weighted_output":
        # The recovered physical flux and log IVAR are deliberately independent of
        # these native channels. Only the noisy symmetric targets determine the loss.
        prediction = prediction._replace(weighted_flux=(flux - 1.0) * w + 0.3, norm_ivar=w + 0.4)
        expected["weighted_channels"] = 0.3**2 + config.gamma_ivar * 0.4**2
    loss, parts = losses.reconstruction_loss(
        prediction, TrainBatch(flux, ivar), config, normalization
    )
    assert float(loss) == pytest.approx(expected[config.reconstruction_loss], rel=1e-4)
    # Every model reports the same three diagnostics, whichever it optimizes.
    assert float(parts["observed_mse"]) == pytest.approx(mse, rel=1e-6)
    assert float(parts["normalized_chi2"]) == pytest.approx(chi2, rel=1e-6)
    assert float(parts["observed_chi2"]) == pytest.approx(300.0 * chi2, rel=1e-4)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_loss_gradients_finite(batch, name):
    _, flux, ivar = batch
    config = model_config(name)
    model = make_model(
        config, ArchitectureConfig(hidden_dims=(16, 8)), n_pixels=N, key=jr.PRNGKey(0)
    )
    objective = Objective(config, RegularizationConfig(), Normalization(mean_train_ivar=300.0))
    (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        model, TrainBatch(flux, ivar), jr.PRNGKey(1), objective
    )
    leaves = jax.tree_util.tree_leaves(grads)
    assert leaves and all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert all(np.isfinite(float(value)) for value in metrics.values())
    expected = metrics["reconstruction"] + metrics["weighted_kl"] + metrics["weighted_mmd"]
    assert float(loss) == pytest.approx(float(expected), rel=1e-6)
