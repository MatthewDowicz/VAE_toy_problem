from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import CONFIG_DIR, MODEL_DIR, model_config
from ivar_vae import metrics
from ivar_vae.config import (
    MODEL_NAMES,
    PRIMARY_MODEL_NAMES,
    BaseConfig,
    EvaluationConfig,
    ModelConfig,
    RegularizationConfig,
    RunConfig,
    build_config,
    resolve_run_config,
    to_plain,
)
from ivar_vae.experiments import plan_experiment, run_status, write_manifest

CONFIGS = CONFIG_DIR.parent


def test_base_config_loads():
    base = BaseConfig.from_yaml(CONFIGS / "base.yaml")
    assert base.architecture.hidden_dims == (128, 64, 32) and base.architecture.latent_dim == 4
    assert base.architecture.activation == "silu"
    assert (base.training.learning_rate, base.training.batch_size, base.training.epochs) == (
        1e-3,
        256,
        100,
    )
    assert base.regularization.mmd_kernel == "rbf" and base.regularization.mmd_estimator == "biased"
    # Frozen by the regularization pilot: the ELBO-matched value 2 / (256 * mean training IVAR).
    assert base.regularization.beta_kl == pytest.approx(2.45e-5)
    assert base.regularization.lambda_mmd == pytest.approx(2.45e-4)
    assert base.regularization.beta_kl == pytest.approx(2 / (256 * 318.24), rel=0.01)
    assert base.wandb.project == "ivar-vae"


def test_model_configs_define_the_ablation_models():
    expected = {
        "flux_only": ("A", "flux", "flux", "mse"),
        "loss_ivar": ("B", "flux", "flux", "weighted_chi2"),
        "input_ivar": ("C", "flux_ivar", "flux", "weighted_chi2"),
        "weighted_input": ("D", "weighted_flux_ivar", "flux", "weighted_chi2"),
        "joint_ivar": ("E", "weighted_flux_ivar", "weighted_flux_ivar", "joint"),
        "weighted_output": (
            "F",
            "weighted_flux_ivar",
            "weighted_flux_norm_ivar",
            "weighted_channels",
        ),
    }
    assert set(expected) == set(MODEL_NAMES) == {path.stem for path in MODEL_DIR.glob("*.yaml")}
    for name, (model_id, inputs, outputs, loss) in expected.items():
        config = model_config(name)
        assert (config.name, config.model_id) == (name, model_id)
        assert (config.input_representation, config.output_representation) == (inputs, outputs)
        assert config.reconstruction_loss == loss
        assert (config.gamma_ivar is not None) == (name in ("joint_ivar", "weighted_output"))


def test_model_config_validation():
    with pytest.raises(ValueError, match="requires flux output"):
        ModelConfig("x", "X", "flux", "weighted_flux_ivar", "weighted_chi2")
    with pytest.raises(ValueError, match="requires weighted_flux_ivar output"):
        ModelConfig("x", "X", "flux", "flux", "joint", 1e-3)
    with pytest.raises(ValueError, match="gamma_ivar"):
        ModelConfig("x", "X", "weighted_flux_ivar", "weighted_flux_ivar", "joint")
    with pytest.raises(ValueError, match="gamma_ivar only applies"):
        ModelConfig("x", "X", "flux", "flux", "mse", 1e-3)
    with pytest.raises(ValueError, match="unknown input_representation"):
        ModelConfig("x", "X", "log_flux", "flux", "mse")
    with pytest.raises(ValueError, match="requires weighted_flux_ivar input"):
        ModelConfig("x", "X", "flux", "weighted_flux_norm_ivar", "weighted_channels", 0.03)
    with pytest.raises(ValueError, match="gamma_ivar > 0"):
        ModelConfig(
            "x", "X", "weighted_flux_ivar", "weighted_flux_norm_ivar", "weighted_channels", 0
        )


def test_evaluation_config_uses_the_bins_of_the_pretraining_figures():
    config = EvaluationConfig.from_yaml(CONFIGS / "evaluation.yaml")
    np.testing.assert_array_equal(config.snr.bin_edges, metrics.SNR_BIN_EDGES)
    assert (config.snr.low_snr_max, config.snr.medium_snr_max) == (3.0, 10.0)
    assert config.line_windows.as_tuple() == ((0.0, 0.5), (0.5, 1.0))
    assert (config.posterior.mean_draws_training, config.posterior.mean_draws_final) == (64, 256)
    assert config.validation_subset_size == 2000 and config.prior.n_samples == 10_000
    assert config.sensitivity.n_ratios == 41 and config.sensitivity.total_ivar == 26.0
    streams = {
        config.stream_seed(name)
        for name in ("subset", "oracle", "posterior", "prior", "sensitivity", "bootstrap")
    }
    assert len(streams) == 6


def test_unknown_and_malformed_keys_are_rejected(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text("training:\n  learning_rat: 0.01\n")
    with pytest.raises(ValueError, match="unknown keys in .*training"):
        BaseConfig.from_yaml(path)
    assert (
        build_config(RegularizationConfig, {"beta_kl": "1e-5"}).beta_kl == 1e-5
    )  # YAML reads 1e-5 as text
    with pytest.raises(ValueError, match="integer"):
        BaseConfig.from_yaml(_write(tmp_path / "b.yaml", "training:\n  batch_size: 12.5\n"))
    with pytest.raises(ValueError, match="mode"):
        BaseConfig.from_yaml(_write(tmp_path / "c.yaml", "wandb:\n  mode: sometimes\n"))
    with pytest.raises(ValueError, match="odd"):
        EvaluationConfig.from_yaml(_write(tmp_path / "d.yaml", "sensitivity:\n  n_ratios: 40\n"))


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_resolve_run_config_applies_overrides():
    base = BaseConfig.from_yaml(CONFIGS / "base.yaml")
    run = resolve_run_config(
        base, model_config("joint_ivar"), seed=43, dataset="data/regional_snr", output="runs/x", group="g",
        epochs=30, regularization_scale=0.1, gamma_ivar=3e-3, wandb_mode="disabled", max_steps=100,
    )  # fmt: skip
    assert run.run_name == "E-joint-ivar-z4-seed43"
    assert run.training.epochs == 30 and run.max_steps == 100
    assert run.regularization.beta_kl == pytest.approx(0.1 * base.regularization.beta_kl)
    assert run.regularization.lambda_mmd == pytest.approx(0.1 * base.regularization.lambda_mmd)
    assert run.regularization.mmd_bandwidth == base.regularization.mmd_bandwidth
    assert run.model.gamma_ivar == 3e-3 and run.wandb.mode == "disabled"
    assert RunConfig.from_dict(to_plain(run)) == run  # round-trips through its saved form
    pinned = resolve_run_config(
        base, model_config("flux_only"), seed=1, dataset="d", output="o", group="g",
        beta_kl=2e-4, lambda_mmd=5e-3, regularization_scale=10.0,
    )  # fmt: skip
    assert pinned.regularization.beta_kl == pytest.approx(2e-3)
    assert pinned.regularization.lambda_mmd == pytest.approx(5e-2)
    with pytest.raises(ValueError, match="gamma_ivar does not apply"):
        resolve_run_config(
            base,
            model_config("flux_only"),
            seed=1,
            dataset="d",
            output="o",
            group="g",
            gamma_ivar=1.0,
        )


@pytest.mark.parametrize(
    ("name", "n_runs"),
    [("smoke_test", 5), ("clean_control", 1), ("constant_control", 2), ("regularization_pilot", 8),
     ("joint_loss_pilot", 3), ("primary_ablation", 30), ("model_a_regularization_check", 6),
     ("weighted_output_pilot", 3), ("weighted_output_extension", 3), ("weighted_output_gpu", 3)],
)  # fmt: skip
def test_experiment_files_expand_to_the_planned_runs(name, n_runs):
    experiment, runs = plan_experiment(CONFIGS / "experiments" / f"{name}.yaml")
    assert experiment["name"] == name and len(runs) == n_runs
    assert len({run.output for run in runs}) == n_runs
    for run in runs:
        assert "--seed" in run.command and str(run.seed) in run.command
        assert ("--benchmarks" in run.command) == (run.dataset != "clean")
        assert Path(run.command[run.command.index("--model") + 1]).is_file()


def test_primary_ablation_grid():
    _, runs = plan_experiment(CONFIGS / "experiments" / "primary_ablation.yaml")
    grid = {(run.dataset, run.model, run.seed) for run in runs}
    assert grid == {
        (d, m, s)
        for d in ("variable_snr", "regional_snr")
        for m in PRIMARY_MODEL_NAMES
        for s in (42, 43, 44)
    }
    assert {run.group for run in runs} == {"variable-snr-v1", "regional-snr-v1"}
    assert all(not run.overrides for run in runs)  # every model shares the base configuration
    assert all(
        run.output.endswith(f"runs/{run.dataset}/{run.model}/seed{run.seed}") for run in runs
    )


def test_pilots_pin_their_base_values():
    _, runs = plan_experiment(CONFIGS / "experiments" / "regularization_pilot.yaml")
    assert {run.overrides["regularization_scale"] for run in runs} == {0.1, 0.245, 1.0, 10.0}
    assert all(
        run.overrides["beta_kl"] == 1e-4 and run.overrides["lambda_mmd"] == 1e-3 for run in runs
    )
    assert {(run.dataset, run.model) for run in runs} == {
        ("regional_snr", "weighted_input"),
        ("clean", "flux_only"),
    }
    _, runs = plan_experiment(CONFIGS / "experiments" / "joint_loss_pilot.yaml")
    assert sorted(run.overrides["gamma_ivar"] for run in runs) == [0.0003, 0.001, 0.003]
    _, runs = plan_experiment(CONFIGS / "experiments" / "weighted_output_pilot.yaml")
    assert sorted(run.overrides["gamma_ivar"] for run in runs) == [0.01, 0.033, 0.1]
    assert {(run.dataset, run.model, run.seed) for run in runs} == {
        ("regional_snr", "weighted_output", 42)
    }


@pytest.mark.parametrize(
    ("experiment", "run_root"),
    [("weighted_output_extension", "runs"), ("weighted_output_gpu", "runs/gpu")],
)
def test_weighted_output_extension_uses_the_primary_controls(experiment, run_root):
    _, runs = plan_experiment(CONFIGS / "experiments" / f"{experiment}.yaml")
    assert {(run.dataset, run.model, run.seed) for run in runs} == {
        ("regional_snr", "weighted_output", seed) for seed in (42, 43, 44)
    }
    assert all(not run.overrides for run in runs)
    assert all(
        run.output.endswith(f"{run_root}/regional_snr/weighted_output/seed{run.seed}")
        for run in runs
    )


def test_experiment_validation_and_manifest(tmp_path):
    bad = _write(tmp_path / "bad.yaml", "name: x\nblocks:\n  - group: g\n    dataset: clean\n    models: [flux_only]\n"
                 "    seeds: [1]\n    learning_rate: 0.1\n    output: runs/{model}\n")  # fmt: skip
    with pytest.raises(ValueError, match="unknown overrides"):
        plan_experiment(bad)
    clash = _write(tmp_path / "clash.yaml", "name: x\nblocks:\n  - group: g\n    dataset: clean\n"
                   "    models: [flux_only]\n    seeds: [1, 2]\n    output: runs/{model}\n")  # fmt: skip
    with pytest.raises(ValueError, match="one output directory"):
        plan_experiment(clash)
    experiment, runs = plan_experiment(
        CONFIGS / "experiments" / "clean_control.yaml", wandb_mode="offline"
    )
    assert runs[0].command[-2:] == ["--wandb-mode", "offline"]
    write_manifest(tmp_path / "manifest.json", experiment, runs)
    import json

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["runs"][0]["model"] == "flux_only" and "command" in manifest["runs"][0]
    assert run_status(tmp_path / "nowhere") == "pending"
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / "metadata.json").write_text('{"status": "completed"}')
    assert run_status(tmp_path / "done") == "completed"
