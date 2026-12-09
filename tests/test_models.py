from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from conftest import model_config
from ivar_vae.config import MODEL_NAMES, ArchitectureConfig
from ivar_vae.models import LOGVAR_MAX, LOGVAR_MIN, make_model, parameter_count
from ivar_vae.representations import input_size, predicted_ivar, prepare_input

N = 256
# Encoder n_in -> 128 -> 64 -> 32 -> 8 and decoder 4 -> 32 -> 64 -> 128 -> n_out. The
# models are not of equal capacity: a second input channel and a second output channel
# each add parameters, which is recorded with every run.
EXPECTED_PARAMETERS = {
    "flux_only": 87_112,
    "loss_ivar": 87_112,
    "input_ivar": 119_880,
    "weighted_input": 119_880,
    "joint_ivar": 152_904,
    "weighted_output": 152_904,
}


@pytest.fixture(params=MODEL_NAMES)
def setup(request):
    config = model_config(request.param)
    model = make_model(config, ArchitectureConfig(), n_pixels=N, key=jr.PRNGKey(0))
    rng = np.random.default_rng(1)
    flux = (1.0 + rng.normal(size=(5, N))).astype(np.float32)
    ivar = rng.uniform(1.0, 2500.0, size=(5, N)).astype(np.float32)
    return (
        config,
        model,
        prepare_input(flux, ivar, config.input_representation, 300.0),
        (flux, ivar),
    )


def test_encoder_shapes(setup):
    config, model, x, _ = setup
    assert x.shape[-1] == input_size(config.input_representation, N)
    mean, logvar = model.encode(x[0])
    assert mean.shape == logvar.shape == (4,)
    assert bool(jnp.all((logvar >= LOGVAR_MIN) & (logvar <= LOGVAR_MAX)))


def test_decoder_shapes(setup):
    config, model, _, _ = setup
    prediction = model.decode(jnp.zeros(4))
    assert prediction.flux.shape == (N,)
    if config.predicts_ivar:
        assert prediction.log_norm_ivar.shape == (N,)
    else:
        assert prediction.log_norm_ivar is None


def test_latent_reparameterization(setup):
    _, model, _, _ = setup
    mean, logvar = jnp.array([0.5, -1.0, 0.0, 2.0]), jnp.log(jnp.array([0.04, 1.0, 4.0, 0.25]))
    key = jr.PRNGKey(3)
    np.testing.assert_allclose(
        model.sample_latent(mean, logvar, key),
        mean + jnp.exp(0.5 * logvar) * jr.normal(key, (4,)),
        rtol=1e-6,
    )
    draws = jax.vmap(lambda k: model.sample_latent(mean, logvar, k))(jr.split(key, 20_000))
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.05)
    np.testing.assert_allclose(draws.std(axis=0), jnp.exp(0.5 * logvar), rtol=0.03)


def test_deterministic_reconstruction(setup):
    _, model, x, _ = setup
    mean, _ = model.encode(x[0])
    np.testing.assert_array_equal(model.decode(mean).flux, model.decode(mean).flux)


def test_stochastic_reconstruction(setup):
    _, model, x, _ = setup
    first = model(x[0], key=jr.PRNGKey(0))
    again = model(x[0], key=jr.PRNGKey(0))
    other = model(x[0], key=jr.PRNGKey(1))
    np.testing.assert_array_equal(first.prediction.flux, again.prediction.flux)
    assert not np.allclose(first.latent, other.latent)
    assert not np.allclose(first.prediction.flux, other.prediction.flux)
    np.testing.assert_array_equal(first.mean, other.mean)


def test_joint_ivar_positive(setup):
    config, model, _, _ = setup
    if not config.predicts_ivar:
        pytest.skip("only Models E and F predict IVAR")
    latents = 5.0 * jr.normal(jr.PRNGKey(0), (64, 4))
    ivar = predicted_ivar(jax.vmap(model.decode)(latents), 300.0)
    assert bool(jnp.all(ivar > 0)) and bool(jnp.all(jnp.isfinite(ivar)))


def test_jit_forward_pass(setup):
    _, model, x, _ = setup
    compiled = eqx.filter_jit(lambda m, xi, k: m(xi, key=k))
    reference = model(x[0], key=jr.PRNGKey(0))
    out = compiled(model, x[0], jr.PRNGKey(0))
    np.testing.assert_allclose(out.prediction.flux, reference.prediction.flux, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out.mean, reference.mean, rtol=1e-5, atol=1e-6)


def test_batched_forward_pass(setup):
    _, model, x, _ = setup
    keys = jr.split(jr.PRNGKey(0), x.shape[0])
    batched = jax.vmap(lambda xi, k: model(xi, key=k))(x, keys)
    for i in range(x.shape[0]):
        single = model(x[i], key=keys[i])
        np.testing.assert_allclose(
            batched.prediction.flux[i], single.prediction.flux, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(batched.logvar[i], single.logvar, rtol=1e-5, atol=1e-5)


def test_parameter_count(setup):
    config, model, _, _ = setup
    assert parameter_count(model) == EXPECTED_PARAMETERS[config.name]


def test_flux_only_models_cannot_see_ivar(setup):
    """Models A and B encode a spectrum identically whatever IVAR accompanies it."""
    config, model, x, (flux, ivar) = setup
    other = prepare_input(flux, 50.0 * ivar[::-1], config.input_representation, 300.0)
    same = np.array_equal(model.encode(x[0])[0], model.encode(other[0])[0])
    assert same is not config.uses_ivar_input


def test_models_with_one_seed_share_initialization_when_shapes_agree():
    """A/B, C/D and E/F start from identical weights for the same key."""
    architecture = ArchitectureConfig()
    for first, second in (
        ("flux_only", "loss_ivar"),
        ("input_ivar", "weighted_input"),
        ("joint_ivar", "weighted_output"),
    ):
        a = make_model(model_config(first), architecture, n_pixels=N, key=jr.PRNGKey(5))
        b = make_model(model_config(second), architecture, n_pixels=N, key=jr.PRNGKey(5))
        for leaf_a, leaf_b in zip(
            jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_inexact_array)),
            jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_inexact_array)),
            strict=True,
        ):
            np.testing.assert_array_equal(leaf_a, leaf_b)
