from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from conftest import CONFIG_DIR, N_TEST_SAMPLES, NOISY_REGIMES, REGIMES, load_config
from ivar_vae.config import DataConfig
from ivar_vae.data import (
    conflicting_line_spectrum,
    dataset_checksum,
    generate_split,
    load_dataset,
    regional_ivar,
    save_dataset,
)


@pytest.mark.parametrize("name", REGIMES)
def test_configs_load_with_plan_defaults(name):
    config = DataConfig.from_yaml(CONFIG_DIR / f"{name}.yaml")
    assert config.name == name
    assert (config.n_pixels, config.n_train, config.n_val, config.n_test) == (
        256,
        50_000,
        10_000,
        10_000,
    )


def test_config_rejects_inconsistent_noise_settings():
    with pytest.raises(ValueError, match="requires snr_distribution"):
        DataConfig(name="bad", noise_regime="constant", snr_distribution="log_uniform")
    with pytest.raises(ValueError, match="snr_fixed"):
        DataConfig(name="bad", noise_regime="constant", snr_distribution="fixed")


def test_config_rejects_unknown_yaml_keys(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("name: typo\nn_pixel: 128\n")
    with pytest.raises(ValueError, match="unknown keys"):
        DataConfig.from_yaml(path)


@pytest.mark.parametrize("name", REGIMES)
def test_shapes(datasets, name):
    dataset = datasets[name]
    n_regions = 2 if name == "regional_snr" else 1
    assert dataset.wavelength.shape == (256,)
    assert dataset.flux_true.shape == dataset.flux_obs.shape == dataset.ivar.shape
    assert dataset.flux_obs.shape == (N_TEST_SAMPLES, 256)
    assert dataset.alpha.shape == (N_TEST_SAMPLES,)
    assert dataset.snr.shape == (N_TEST_SAMPLES, n_regions)


def test_flux_matches_closed_form(model):
    alpha = np.array([0.0, 0.3, 1.0])
    x = model.wavelength
    g1 = np.exp(-0.5 * ((x - 0.30) / 0.025) ** 2)
    g2 = np.exp(-0.5 * ((x - 0.70) / 0.025) ** 2)
    expected = 1.0 + alpha[:, None] * g1 + (1.0 - alpha[:, None]) * g2
    np.testing.assert_allclose(model.flux(alpha), expected, rtol=0, atol=1e-14)


def test_intrinsic_flux_conservation(datasets, model):
    """Every spectrum has the same total integrated line flux, split as alpha : 1 - alpha."""
    dataset = datasets["clean"]
    line_fluxes = model.line_fluxes(dataset.flux_true)
    total = model.total_line_flux
    np.testing.assert_allclose(line_fluxes.sum(axis=1), total, rtol=1e-12)
    np.testing.assert_allclose(line_fluxes[:, 0], dataset.alpha * total, rtol=0, atol=1e-12)
    np.testing.assert_allclose(line_fluxes[:, 1], (1 - dataset.alpha) * total, rtol=0, atol=1e-12)


def test_alpha_is_uniform(datasets):
    alpha = datasets["regional_snr"].alpha
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0
    assert stats.kstest(alpha, "uniform").pvalue > 1e-3
    assert alpha.mean() == pytest.approx(0.5, abs=0.01)
    assert alpha.std() == pytest.approx(np.sqrt(1 / 12), abs=0.005)


def test_clean_regime_has_no_noise(datasets):
    dataset = datasets["clean"]
    np.testing.assert_array_equal(dataset.flux_obs, dataset.flux_true)
    assert np.all(np.isinf(dataset.ivar))


def test_constant_regime_ivar(datasets):
    np.testing.assert_array_equal(datasets["constant_snr"].ivar, 100.0)


def test_spectrum_regime_ivar_is_flat_within_each_spectrum(datasets):
    dataset = datasets["variable_snr"]
    np.testing.assert_array_equal(dataset.ivar, np.broadcast_to(dataset.snr**2, dataset.ivar.shape))


def test_regional_regime_ivar_follows_the_boundary(datasets):
    dataset = datasets["regional_snr"]
    first = dataset.wavelength < 0.5
    assert first.sum() == (~first).sum() == 128
    np.testing.assert_array_equal(dataset.ivar[:, first], np.tile(dataset.snr[:, :1] ** 2, 128))
    np.testing.assert_array_equal(dataset.ivar[:, ~first], np.tile(dataset.snr[:, 1:] ** 2, 128))


@pytest.mark.parametrize("name", ["variable_snr", "regional_snr"])
def test_snr_is_log_uniform(datasets, name):
    snr = datasets[name].snr
    assert snr.min() >= 1.0 and snr.max() <= 50.0
    for region in snr.T:
        scaled = np.log(region) / np.log(50.0)
        assert stats.kstest(scaled, "uniform").pvalue > 1e-3


@pytest.mark.parametrize("name", ["variable_snr", "regional_snr"])
def test_noise_level_is_independent_of_alpha(datasets, name):
    dataset = datasets[name]
    # Under independence the rank correlation is ~N(0, 1/N); allow 4 sigma.
    tolerance = 4.0 / np.sqrt(len(dataset))
    for region in dataset.snr.T:
        assert abs(stats.spearmanr(dataset.alpha, region).statistic) < tolerance


def test_regional_noise_levels_are_independent(datasets):
    snr = datasets["regional_snr"].snr
    assert abs(stats.spearmanr(snr[:, 0], snr[:, 1]).statistic) < 4.0 / np.sqrt(len(snr))


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_standardized_noise_residuals_are_unit_normal(datasets, name):
    dataset = datasets[name]
    z = np.sqrt(dataset.ivar) * (dataset.flux_obs - dataset.flux_true)
    n = z.size
    assert abs(z.mean()) < 4.0 / np.sqrt(n)
    assert abs(z.var() - 1.0) < 4.0 * np.sqrt(2.0 / n)
    # Per-pixel variance: no wavelength receives the wrong noise level.
    per_pixel = z.var(axis=0)
    assert np.all(np.abs(per_pixel - 1.0) < 5.0 * np.sqrt(2.0 / z.shape[0]))
    assert stats.kstest(z[:200].ravel(), "norm").pvalue > 1e-3


def test_generation_is_deterministic_and_seed_dependent():
    config = replace(load_config("regional_snr"), n_train=500)
    first = generate_split(config, "train")
    assert dataset_checksum(first) == dataset_checksum(generate_split(config, "train"))
    reseeded = generate_split(replace(config, data_seed=43), "train")
    assert dataset_checksum(first) != dataset_checksum(reseeded)


def test_splits_are_distinct():
    config = replace(load_config("regional_snr"), n_train=500, n_val=500, n_test=500)
    alphas = [generate_split(config, split).alpha for split in ("train", "val", "test")]
    assert not np.array_equal(alphas[0], alphas[1])
    assert not np.array_equal(alphas[1], alphas[2])


def test_split_is_unchanged_by_the_size_of_other_splits():
    config = replace(load_config("regional_snr"), n_train=500, n_val=300)
    resized = replace(config, n_train=50)
    assert dataset_checksum(generate_split(config, "val")) == dataset_checksum(
        generate_split(resized, "val")
    )


def test_regimes_share_intrinsic_spectra_and_noise_draws(datasets):
    """Matched regimes differ only in the noise level applied to the same draws."""
    variable, regional = datasets["variable_snr"], datasets["regional_snr"]
    np.testing.assert_array_equal(variable.alpha, regional.alpha)
    np.testing.assert_array_equal(datasets["clean"].flux_true, regional.flux_true)
    z_variable = np.sqrt(variable.ivar) * (variable.flux_obs - variable.flux_true)
    z_regional = np.sqrt(regional.ivar) * (regional.flux_obs - regional.flux_true)
    np.testing.assert_allclose(z_variable, z_regional, rtol=0, atol=1e-9)


def test_save_load_round_trip(tmp_path):
    dataset = generate_split(replace(load_config("regional_snr"), n_train=100), "train")
    path = tmp_path / "regional" / "train.npz"
    save_dataset(dataset, path)
    assert dataset_checksum(load_dataset(path)) == dataset_checksum(dataset)


def test_regional_ivar_broadcasts(model):
    ivar = regional_ivar(model.wavelength, np.array([1.0, 4.0]), 25.0, boundary=0.5)
    assert ivar.shape == (2, 256)
    np.testing.assert_array_equal(ivar[:, 0], [1.0, 4.0])
    np.testing.assert_array_equal(ivar[:, -1], [25.0, 25.0])


def test_conflicting_spectrum_matches_each_line_separately(model):
    flux = conflicting_line_spectrum(model, 0.8, 0.2, boundary=0.5)
    first = model.wavelength < 0.5
    np.testing.assert_array_equal(flux[first], model.flux(0.8)[first])
    np.testing.assert_array_equal(flux[~first], model.flux(0.2)[~first])
    # Agreeing lines put the profile back on the intrinsic manifold.
    np.testing.assert_array_equal(
        conflicting_line_spectrum(model, 0.4, 0.4, boundary=0.5), model.flux(0.4)
    )


# --------------------------------------------------------------------------------------
# Sample identifiers, saved dataset directories and training batches
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", REGIMES)
def test_alpha_support(datasets, name):
    alpha = datasets[name].alpha
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0


def test_intrinsic_population_moments(datasets):
    """Sampled mean and variance agree with the uniform prior within sampling error."""
    alpha = datasets["regional_snr"].alpha
    n = alpha.size
    assert abs(alpha.mean() - 0.5) < 4.0 * np.sqrt(1 / 12 / n)
    assert abs(alpha.var() - 1 / 12) < 4.0 * np.sqrt((1 / 80 - 1 / 144) / n)


@pytest.mark.parametrize("name", NOISY_REGIMES)
def test_ivar_positive(datasets, name):
    ivar = datasets[name].ivar
    assert np.all(np.isfinite(ivar)) and ivar.min() > 0
    np.testing.assert_array_equal(datasets[name].finite_ivar(), ivar)


def test_noiseless_split_trains_with_unit_weights(datasets):
    """Noiseless data has no physical IVAR: weighted objectives see unit weights there."""
    clean = datasets["clean"]
    assert clean.is_noiseless and not datasets["constant_snr"].is_noiseless
    np.testing.assert_array_equal(clean.finite_ivar(), 1.0)
    batch = clean.train_batch()
    assert np.all(np.isfinite(batch.ivar)) and batch.flux_obs.dtype == np.float32


def test_split_disjointness():
    """No sample identifier is shared between splits, whatever their sizes."""
    config = replace(load_config("regional_snr"), n_train=700, n_val=300, n_test=200)
    ids = [generate_split(config, split).sample_id for split in ("train", "val", "test")]
    combined = np.concatenate(ids)
    assert np.unique(combined).size == combined.size == 1200
    assert all(np.unique(part).size == part.size and part.dtype == np.int64 for part in ids)
    resized = replace(config, n_train=5)
    np.testing.assert_array_equal(generate_split(resized, "val").sample_id, ids[1])


def test_data_reproducibility(tmp_path):
    """The same configuration and seed reproduce a saved dataset bit for bit."""
    from ivar_vae.data import load_metadata, load_split, write_dataset_dir

    config = replace(load_config("regional_snr"), n_train=300, n_val=100, n_test=50)
    first = write_dataset_dir(config, tmp_path / "a")
    second = write_dataset_dir(config, tmp_path / "b")
    assert first["splits"] == second["splits"]
    other = write_dataset_dir(replace(config, data_seed=7), tmp_path / "c")
    assert other["splits"]["train"]["sha256"] != first["splits"]["train"]["sha256"]
    loaded = load_split(tmp_path / "a", "val")
    assert dataset_checksum(loaded) == dataset_checksum(generate_split(config, "val"))
    assert load_metadata(tmp_path / "a")["data_seed"] == 42


def test_dataset_directory_contents(tmp_path):
    from ivar_vae.data import (
        SpectralModel,
        load_data_config,
        load_normalization,
        load_split,
        write_dataset_dir,
    )

    config = replace(load_config("regional_snr"), n_train=300, n_val=100, n_test=50)
    write_dataset_dir(config, tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {
        "train.npz",
        "val.npz",
        "test.npz",
        "metadata.json",
        "config.yaml",
        "normalization.json",
    }
    assert load_data_config(tmp_path) == config
    with np.load(tmp_path / "val.npz") as archive:
        expected = {
            "wavelength",
            "g1",
            "g2",
            "alpha",
            "flux_true",
            "flux_obs",
            "ivar",
            "snr",
            "sample_id",
        }
        assert set(archive.files) == expected
        model = SpectralModel.from_config(config)
        np.testing.assert_array_equal(archive["g1"], model.g1)
        np.testing.assert_array_equal(archive["g2"], model.g2)
    # The normalization comes from the training split alone.
    train, val = load_split(tmp_path, "train"), load_split(tmp_path, "val")
    normalization = load_normalization(tmp_path)
    assert normalization.mean_train_ivar == pytest.approx(train.ivar.mean(), rel=1e-12)
    assert normalization.mean_train_ivar != pytest.approx(val.ivar.mean(), rel=1e-6)
    assert normalization.continuum == config.continuum


def test_corrupted_or_missing_split_is_detected(tmp_path):
    from ivar_vae.data import load_split, write_dataset_dir

    config = replace(load_config("constant_snr"), n_train=64, n_val=32, n_test=16)
    write_dataset_dir(config, tmp_path)
    with np.load(tmp_path / "val.npz") as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["flux_obs"][0, 0] += 1e-9
    np.savez(tmp_path / "val.npz", **arrays)
    with pytest.raises(ValueError, match="checksum"):
        load_split(tmp_path, "val")
    assert len(load_split(tmp_path, "val", verify=False)) == 32
    (tmp_path / "test.npz").unlink()
    with pytest.raises(FileNotFoundError, match="generate_data"):
        load_split(tmp_path, "test")


def test_constant_dataset_normalization_makes_weights_exactly_one(tmp_path):
    """With constant IVAR, w / mean_train_ivar is exactly 1, so chi-squared is the MSE."""
    from ivar_vae.data import load_normalization, load_split, write_dataset_dir

    write_dataset_dir(
        replace(load_config("constant_snr"), n_train=500, n_val=10, n_test=10), tmp_path
    )
    normalization = load_normalization(tmp_path)
    assert normalization.mean_train_ivar == 100.0
    batch = load_split(tmp_path, "train").train_batch()
    np.testing.assert_array_equal(batch.ivar / np.float32(normalization.mean_train_ivar), 1.0)


def test_noiseless_dataset_normalization(tmp_path):
    from ivar_vae.data import load_normalization, write_dataset_dir

    write_dataset_dir(replace(load_config("clean"), n_train=50, n_val=10, n_test=10), tmp_path)
    assert load_normalization(tmp_path).mean_train_ivar == 1.0


def test_dataset_take_and_batches(datasets):
    dataset = datasets["regional_snr"]
    rows = np.array([5, 2, 9])
    subset = dataset.take(rows)
    np.testing.assert_array_equal(subset.sample_id, dataset.sample_id[rows])
    np.testing.assert_array_equal(subset.flux_obs, dataset.flux_obs[rows])
    np.testing.assert_array_equal(subset.wavelength, dataset.wavelength)
    evaluation = subset.eval_batch()
    assert evaluation._fields == ("flux_obs", "ivar", "flux_true", "alpha", "sample_id")
    assert subset.train_batch()._fields == ("flux_obs", "ivar")


def test_ivar_range_of_each_regime():
    assert load_config("regional_snr").ivar_range == (1.0, 2500.0)
    assert load_config("constant_snr").ivar_range == (100.0, 100.0)
    assert load_config("clean").ivar_range == (float("inf"), float("inf"))
