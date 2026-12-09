from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import REGIMES, load_config
from ivar_vae.data import Dataset, SpectralModel, generate_split
from ivar_vae.validation import validate_split

N_VALIDATION_SAMPLES = 5_000


def _split(name: str):
    config = replace(load_config(name), n_val=N_VALIDATION_SAMPLES)
    return config, SpectralModel.from_config(config), generate_split(config, "val")


@pytest.mark.parametrize("name", REGIMES)
def test_generated_data_passes_every_check(name):
    config, model, dataset = _split(name)
    checks = validate_split(dataset, model, config)
    assert not [check.name for check in checks if not check.ok]
    assert all(type(check.ok) is bool and type(check.value) is float for check in checks)
    names = [check.name for check in checks]
    assert len(set(names)) == len(names)
    if name == "regional_snr":
        assert {
            "Spearman(alpha, S_1)",
            "Spearman(alpha, S_2)",
            "Spearman(alpha, w_1 / w_2)",
        } <= set(names)


def test_misreported_ivar_is_caught():
    """Noise twice as large as the stored IVAR claims must fail the residual checks."""
    config, model, dataset = _split("regional_snr")
    arrays = dataset.arrays()
    arrays["flux_obs"] = dataset.flux_true + 2.0 * (dataset.flux_obs - dataset.flux_true)
    failed = {c.name for c in validate_split(Dataset(**arrays), model, config) if not c.ok}
    assert "pixel residual variance" in failed
    assert "MLE residual variance" in failed
    assert "posterior PIT ~ uniform (KS p)" in failed


def test_noise_correlated_with_alpha_is_caught():
    config, model, dataset = _split("variable_snr")
    order = np.argsort(dataset.alpha)
    arrays = {
        key: value if key == "wavelength" else value[order]
        for key, value in dataset.arrays().items()
    }
    # Re-pair the sorted spectra with sorted noise levels: alpha now tracks S/N.
    by_snr = np.argsort(dataset.snr[:, 0])
    for key in ("snr", "ivar"):
        arrays[key] = dataset.arrays()[key][by_snr]
    noise = (dataset.flux_obs - dataset.flux_true) * np.sqrt(dataset.ivar)
    arrays["flux_obs"] = arrays["flux_true"] + noise[order] / np.sqrt(arrays["ivar"])
    failed = {c.name for c in validate_split(Dataset(**arrays), model, config) if not c.ok}
    assert "Spearman(alpha, S)" in failed
