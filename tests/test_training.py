from __future__ import annotations

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import model_config
from ivar_vae.config import (
    MODEL_NAMES,
    ArchitectureConfig,
    BaseConfig,
    LoggingConfig,
    RegularizationConfig,
    TrainingConfig,
    WandbConfig,
    resolve_run_config,
)
from ivar_vae.data import load_data_config, load_normalization, load_split
from ivar_vae.models import make_model
from ivar_vae.training import (
    MetricAccumulator,
    Objective,
    epoch_batch_indices,
    load_result,
    make_optimizer,
    run_training,
    step_key,
    stream_key,
    train_step,
    train_steps,
)
from ivar_vae.types import Dataset, EvalBatch, TrainBatch

ARCHITECTURE = ArchitectureConfig(hidden_dims=(32, 16), latent_dim=4)
BATCH = 64


def make_setup(tiny, dataset: str, model_name: str, seed: int = 0, **regularization):
    directory = tiny.data(dataset)
    data_config = load_data_config(directory)
    config = model_config(model_name)
    model = make_model(
        config, ARCHITECTURE, n_pixels=data_config.n_pixels, key=stream_key(seed, "model")
    )
    optimizer = make_optimizer(TrainingConfig())
    batch = load_split(directory, "train").train_batch()
    return {
        "model": model,
        "optimizer": optimizer,
        "opt_state": optimizer.init(eqx.filter(model, eqx.is_inexact_array)),
        "objective": Objective(
            config, RegularizationConfig(**regularization), load_normalization(directory)
        ),
        "data": TrainBatch(jnp.asarray(batch.flux_obs), jnp.asarray(batch.ivar)),
        "seed": seed,
    }


def leaves(model):
    return [
        np.asarray(leaf)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    ]


def run_steps(setup, n_steps: int, first_step: int = 0):
    n = setup["data"].flux_obs.shape[0]
    indices = epoch_batch_indices(n, BATCH, setup["seed"], 0)[:n_steps]
    return train_steps(
        setup["model"],
        setup["opt_state"],
        setup["data"],
        indices,
        jnp.asarray(first_step),
        stream_key(setup["seed"], "latent"),
        setup["objective"],
        setup["optimizer"],
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_single_training_step(tiny, name):
    setup = make_setup(tiny, "regional_snr", name)
    batch = TrainBatch(setup["data"].flux_obs[:BATCH], setup["data"].ivar[:BATCH])
    model, _, metrics = train_step(
        setup["model"],
        setup["opt_state"],
        batch,
        step_key(0, 0),
        setup["objective"],
        setup["optimizer"],
    )
    expected = {"loss", "reconstruction", "observed_mse", "observed_chi2", "normalized_chi2",
                "kl", "mmd", "weighted_kl", "weighted_mmd", "grad_norm"}  # fmt: skip
    assert expected <= set(metrics)
    assert ({"flux_loss", "ivar_loss", "weighted_ivar_loss"} <= set(metrics)) == (
        name in ("joint_ivar", "weighted_output")
    )
    assert all(np.isfinite(float(value)) for value in metrics.values())
    # test_parameters_update: every trainable array moves.
    assert all(
        not np.array_equal(a, b) for a, b in zip(leaves(model), leaves(setup["model"]), strict=True)
    )


def test_parameters_update(tiny):
    setup = make_setup(tiny, "regional_snr", "weighted_input")
    model, opt_state, _ = run_steps(setup, 3)
    assert all(
        not np.array_equal(a, b) for a, b in zip(leaves(model), leaves(setup["model"]), strict=True)
    )
    assert int(opt_state[0].count) == 3


def test_no_ground_truth_in_training(tiny):
    """A training batch has no field for the truth, and training cannot depend on it."""
    assert TrainBatch._fields == ("flux_obs", "ivar")
    assert {"flux_true", "alpha"} <= set(EvalBatch._fields)
    dataset = load_split(tiny.data("regional_snr"), "train")
    assert isinstance(dataset.train_batch(), TrainBatch)
    arrays = dataset.arrays()
    corrupted = Dataset(
        **{**arrays, "flux_true": arrays["flux_true"] * 0 - 99, "alpha": arrays["alpha"] * 0 - 99}
    )
    for a, b in zip(dataset.train_batch(), corrupted.train_batch(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_same_seed_reproducibility(tiny):
    first, _, metrics = run_steps(make_setup(tiny, "regional_snr", "input_ivar", seed=3), 8)
    again, _, metrics_again = run_steps(make_setup(tiny, "regional_snr", "input_ivar", seed=3), 8)
    other, _, _ = run_steps(make_setup(tiny, "regional_snr", "input_ivar", seed=4), 8)
    for a, b in zip(leaves(first), leaves(again), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(metrics["loss"], metrics_again["loss"])
    assert any(not np.allclose(a, b) for a, b in zip(leaves(first), leaves(other), strict=True))


def test_compiled_epoch_matches_single_steps(tiny):
    """The scanned epoch is the same computation as calling the step in a loop."""
    setup = make_setup(tiny, "regional_snr", "joint_ivar", seed=1)
    scanned, _, scanned_metrics = run_steps(setup, 4)
    indices = np.asarray(epoch_batch_indices(setup["data"].flux_obs.shape[0], BATCH, 1, 0))[:4]
    model, opt_state = setup["model"], setup["opt_state"]
    looped = []
    for step, rows in enumerate(indices):
        batch = TrainBatch(setup["data"].flux_obs[rows], setup["data"].ivar[rows])
        model, opt_state, metrics = train_step(
            model, opt_state, batch, step_key(1, step), setup["objective"], setup["optimizer"]
        )
        looped.append(float(metrics["loss"]))
    np.testing.assert_allclose(scanned_metrics["loss"], looped, rtol=1e-5)
    for a, b in zip(leaves(scanned), leaves(model), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


def test_constant_ivar_ab_equivalence(tiny):
    """With constant IVAR, Models A and B have the same objective and the same trajectory."""
    a_model, _, a_metrics = run_steps(make_setup(tiny, "constant_snr", "flux_only"), 10)
    b_model, _, b_metrics = run_steps(make_setup(tiny, "constant_snr", "loss_ivar"), 10)
    np.testing.assert_allclose(a_metrics["loss"], b_metrics["loss"], rtol=1e-5)
    np.testing.assert_allclose(a_metrics["grad_norm"], b_metrics["grad_norm"], rtol=1e-4)
    np.testing.assert_allclose(a_metrics["observed_mse"], b_metrics["normalized_chi2"], rtol=1e-5)
    for a, b in zip(leaves(a_model), leaves(b_model), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


def test_ab_differ_under_heteroscedastic_noise(tiny):
    """The equivalence is specific to constant IVAR: with varying IVAR the objectives differ."""
    _, _, a_metrics = run_steps(make_setup(tiny, "regional_snr", "flux_only"), 3)
    _, _, b_metrics = run_steps(make_setup(tiny, "regional_snr", "loss_ivar"), 3)
    assert not np.allclose(a_metrics["reconstruction"], b_metrics["reconstruction"], rtol=0.05)


def test_small_batch_overfit(tiny):
    """A debugging control: a weakly regularized model can memorize a few clean spectra."""
    setup = make_setup(tiny, "clean", "flux_only", beta_kl=1e-7, lambda_mmd=0.0)
    indices = jnp.tile(jnp.arange(BATCH)[None, :], (600, 1))
    _, _, metrics = train_steps(
        setup["model"], setup["opt_state"], setup["data"], indices, jnp.asarray(0),
        stream_key(0, "latent"), setup["objective"], setup["optimizer"],
    )  # fmt: skip
    mse = np.asarray(metrics["observed_mse"])
    assert mse[-20:].mean() < mse[:5].mean() / 20.0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_finite_training(tiny, name):
    model, opt_state, metrics = run_steps(make_setup(tiny, "regional_snr", name), 12)
    assert all(np.all(np.isfinite(np.asarray(series))) for series in metrics.values())
    assert all(np.all(np.isfinite(leaf)) for leaf in leaves(model))
    assert all(
        np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(opt_state)
    )


def test_epoch_batch_indices():
    first = np.asarray(epoch_batch_indices(1000, 64, seed=5, epoch=0))
    assert first.shape == (15, 64)
    assert np.unique(first).size == first.size and first.max() < 1000
    np.testing.assert_array_equal(first, epoch_batch_indices(1000, 64, seed=5, epoch=0))
    assert not np.array_equal(first, epoch_batch_indices(1000, 64, seed=5, epoch=1))
    assert not np.array_equal(first, epoch_batch_indices(1000, 64, seed=6, epoch=0))
    ordered = np.asarray(epoch_batch_indices(1000, 64, seed=5, epoch=0, shuffle=False))
    np.testing.assert_array_equal(ordered.ravel(), np.arange(960))


def test_random_streams_are_independent():
    keys = [
        np.asarray(jax.random.key_data(stream_key(0, name)))
        for name in ("model", "shuffle", "latent")
    ]
    assert len({key.tobytes() for key in keys}) == 3
    assert not np.array_equal(
        jax.random.key_data(step_key(0, 1)), jax.random.key_data(step_key(0, 2))
    )
    assert not np.array_equal(
        jax.random.key_data(step_key(0, 1)), jax.random.key_data(step_key(1, 1))
    )


def test_metric_accumulator_averages_over_intervals():
    accumulator = MetricAccumulator(every=4)
    closed = accumulator.add({"loss": np.arange(6.0)}, first_step=0)
    assert closed == [(4, {"loss": 1.5})]
    closed = accumulator.add({"loss": np.arange(6.0, 9.0)}, first_step=6)
    assert closed == [(8, {"loss": 5.5})]


def tiny_run(
    tiny, output, model_name="weighted_input", dataset="regional_snr", epochs=2, **overrides
):
    base = BaseConfig(
        architecture=ARCHITECTURE,
        training=TrainingConfig(batch_size=BATCH, epochs=epochs),
        logging=LoggingConfig(train_every_steps=5, checkpoint_every_epochs=1),
        wandb=WandbConfig(mode="disabled"),
    )
    benchmarks = None if dataset == "clean" else tiny.benchmark(dataset)
    return resolve_run_config(
        base, model_config(model_name), seed=42, dataset=tiny.data(dataset), output=output,
        group="test", benchmarks=benchmarks, eval_config=tiny.eval_config, **overrides,
    )  # fmt: skip


def test_run_training_end_to_end(tiny, tmp_path):
    run = tiny_run(tiny, tmp_path / "run")
    metrics = run_training(run, verbose=False)
    out = tmp_path / "run"
    for relative in (
        "config.yaml", "normalization.json", "metadata.json",
        "checkpoints/final.eqx", "checkpoints/training_state.eqx", "checkpoints/epoch0001.eqx",
        "metrics/training_history.csv", "metrics/validation_history.csv", "metrics/validation_final.json",
        "predictions/validation.npz", "predictions/sensitivity_validation.npz",
        "figures/reconstructions.pdf", "figures/alpha_recovery.pdf", "figures/error_vs_snr.pdf",
        "figures/alpha_distribution.pdf", "figures/line_flux_joint.pdf", "figures/ivar_sensitivity.pdf",
    ):  # fmt: skip
        assert (out / relative).is_file(), relative
    assert all(np.isfinite(value) for value in metrics.values())
    steps = 2 * (768 // BATCH)
    history = (out / "metrics" / "training_history.csv").read_text().strip().splitlines()
    assert len(history) == 1 + steps // 5
    validation = (out / "metrics" / "validation_history.csv").read_text().strip().splitlines()
    assert (
        len(validation) == 1 + 2 and "val/reconstruction/posterior_mean/alpha_rmse" in validation[0]
    )
    result = load_result(out, "validation")
    assert result.predictions["alpha_posterior_mean"].shape == (400,)
    assert result.metrics == pytest.approx(metrics)


def test_clean_control_runs_without_a_benchmark(tiny, tmp_path):
    metrics = run_training(
        tiny_run(tiny, tmp_path / "clean", "flux_only", "clean", epochs=1), verbose=False
    )
    assert "reconstruction/posterior_mean/alpha_rmse" in metrics
    assert not any(key.startswith("sensitivity/") for key in metrics)
    assert not (tmp_path / "clean" / "figures" / "ivar_sensitivity.pdf").exists()


def test_max_steps_stops_early(tiny, tmp_path):
    run = replace(tiny_run(tiny, tmp_path / "short"), max_steps=7)
    run_training(run, verbose=False)
    rows = (
        (tmp_path / "short" / "metrics" / "training_history.csv").read_text().strip().splitlines()
    )
    assert len(rows) == 2  # header plus the single completed interval of five steps


def test_evaluate_run_reproduces_the_training_evaluation(tiny, tmp_path):
    """Re-evaluating the final checkpoint gives the numbers training wrote, and other splits work."""
    from ivar_vae.benchmarks import build_benchmark, save_benchmark
    from ivar_vae.config import EvaluationConfig
    from ivar_vae.training import evaluate_run

    out = tmp_path / "run"
    trained = run_training(tiny_run(tiny, out, "joint_ivar", epochs=1), verbose=False)
    again = evaluate_run(
        out,
        split="val",
        benchmarks=tiny.benchmark("regional_snr"),
        wandb_mode="disabled",
        verbose=False,
    )
    assert again == pytest.approx(trained, rel=1e-6, abs=1e-9)
    assert (out / "figures" / "validation" / "ivar_sensitivity.pdf").is_file()

    # The held-out split needs its own benchmark; its results are written next to the others.
    directory = tiny.data("regional_snr")
    benchmark = build_benchmark(
        load_split(directory, "test"),
        load_data_config(directory),
        EvaluationConfig.from_yaml(tiny.eval_config),
        "test",
    )
    save_benchmark(benchmark, tmp_path / "benchmark_test")
    held_out = evaluate_run(
        out,
        split="test",
        benchmarks=tmp_path / "benchmark_test",
        wandb_mode="disabled",
        verbose=False,
    )
    assert (out / "metrics" / "test_final.json").is_file() and (
        out / "predictions" / "test.npz"
    ).is_file()
    assert (
        held_out["reconstruction/posterior_mean/alpha_rmse"]
        != trained["reconstruction/posterior_mean/alpha_rmse"]
    )
    with pytest.raises(ValueError, match="sample_id"):
        evaluate_run(
            out,
            split="test",
            benchmarks=tiny.benchmark("regional_snr"),
            wandb_mode="disabled",
            verbose=False,
        )
    with pytest.raises(ValueError, match="different normalization"):
        evaluate_run(
            out,
            split="val",
            dataset=tiny.data("constant_snr"),
            wandb_mode="disabled",
            verbose=False,
        )
