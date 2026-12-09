from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from conftest import model_config
from ivar_vae import checkpointing
from ivar_vae.training import epoch_batch_indices, run_training, step_key
from test_training import ARCHITECTURE, leaves, make_setup, run_steps, tiny_run


def spec_of(name: str, n_pixels: int = 64, architecture=ARCHITECTURE) -> dict:
    return checkpointing.model_spec(
        model_config(name), architecture, n_pixels=n_pixels, continuum=1.0
    )


def test_checkpoint_roundtrip(tiny, tmp_path):
    setup = make_setup(tiny, "regional_snr", "joint_ivar")
    model, _, _ = run_steps(setup, 3)
    path = tmp_path / "nested" / "model.eqx"
    checkpointing.save_model(path, model, spec_of("joint_ivar"))
    assert not path.with_name("model.eqx.tmp").exists()
    reloaded, spec = checkpointing.load_model(path, spec_of("joint_ivar"))
    assert spec == spec_of("joint_ivar")
    latents = jr.normal(jr.PRNGKey(0), (5, 4))
    before, after = jax.vmap(model.decode)(latents), jax.vmap(reloaded.decode)(latents)
    np.testing.assert_array_equal(before.flux, after.flux)
    np.testing.assert_array_equal(before.log_norm_ivar, after.log_norm_ivar)


def test_optimizer_state_roundtrip(tiny, tmp_path):
    setup = make_setup(tiny, "regional_snr", "weighted_input")
    model, opt_state, _ = run_steps(setup, 5)
    path = tmp_path / "state.eqx"
    checkpointing.save_training_state(
        path, model, opt_state, spec_of("weighted_input"), step=5, epoch=1, seed=0
    )
    loaded_model, loaded_state, header = checkpointing.load_training_state(
        path, setup["optimizer"], spec_of("weighted_input")
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(opt_state), jax.tree_util.tree_leaves(loaded_state), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(leaves(model), leaves(loaded_model), strict=True):
        np.testing.assert_array_equal(a, b)
    assert (header["step"], header["epoch"], header["seed"]) == (5, 1, 0)


def test_rng_state_roundtrip(tiny, tmp_path):
    """Seed, step and epoch are the whole random state: keys and batches follow from them."""
    setup = make_setup(tiny, "regional_snr", "flux_only", seed=11)
    path = tmp_path / "state.eqx"
    checkpointing.save_training_state(
        path, setup["model"], setup["opt_state"], spec_of("flux_only"), step=37, epoch=3, seed=11
    )
    _, _, header = checkpointing.load_training_state(path, setup["optimizer"], spec_of("flux_only"))
    np.testing.assert_array_equal(
        jr.key_data(step_key(header["seed"], header["step"])), jr.key_data(step_key(11, 37))
    )
    np.testing.assert_array_equal(
        epoch_batch_indices(768, 64, header["seed"], header["epoch"]),
        epoch_batch_indices(768, 64, 11, 3),
    )


def test_resume_training(tiny, tmp_path):
    """Stopping after two epochs and resuming gives the uninterrupted four-epoch run."""
    straight = run_training(tiny_run(tiny, tmp_path / "straight", epochs=4), verbose=False)
    run_training(tiny_run(tiny, tmp_path / "resumed", epochs=2), verbose=False)
    resumed = run_training(
        tiny_run(tiny, tmp_path / "resumed", epochs=4), resume=True, verbose=False
    )
    spec = spec_of("weighted_input")
    a, _ = checkpointing.load_model(tmp_path / "straight" / "checkpoints" / "final.eqx", spec)
    b, _ = checkpointing.load_model(tmp_path / "resumed" / "checkpoints" / "final.eqx", spec)
    for x, y in zip(leaves(a), leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
    assert resumed == pytest.approx(straight, rel=1e-4, abs=1e-6)
    rows = (
        (tmp_path / "resumed" / "metrics" / "validation_history.csv")
        .read_text()
        .strip()
        .splitlines()
    )
    assert len(rows) == 1 + 4


def test_config_compatibility(tiny, tmp_path):
    setup = make_setup(tiny, "regional_snr", "flux_only")
    path = tmp_path / "model.eqx"
    checkpointing.save_model(path, setup["model"], spec_of("flux_only"))
    with pytest.raises(ValueError, match="input_representation"):
        checkpointing.load_model(path, spec_of("input_ivar"))
    with pytest.raises(ValueError, match="output_representation"):
        checkpointing.load_model(path, spec_of("joint_ivar"))
    reference = spec_of("flux_only")
    wider = {**reference, "architecture": {**reference["architecture"], "latent_dim": 8}}
    with pytest.raises(ValueError, match="latent_dim"):
        checkpointing.load_model(path, wider)
    with pytest.raises(ValueError, match="n_pixels"):
        checkpointing.load_model(path, spec_of("flux_only", n_pixels=128))
    with pytest.raises(ValueError, match="different model configuration"):
        checkpointing.load_training_state(path, setup["optimizer"], spec_of("weighted_input"))
    # Models A and B are the same network; only their loss differs.
    model, _ = checkpointing.load_model(path, spec_of("loss_ivar"))
    np.testing.assert_array_equal(leaves(model)[0], leaves(setup["model"])[0])


def test_model_rebuilt_from_spec_has_the_saved_structure():
    for name in ("flux_only", "input_ivar", "joint_ivar"):
        model = checkpointing.model_from_spec(spec_of(name))
        assert model.input_representation == model_config(name).input_representation
        assert model.decode(jnp.zeros(4)).flux.shape == (64,)
