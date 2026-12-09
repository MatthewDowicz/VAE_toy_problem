from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from conftest import load_config
from ivar_vae import plotting
from ivar_vae.data import generate_split

N_PLOT_SAMPLES = 4_000
REGIMES = ("variable_snr", "regional_snr")


@pytest.fixture(scope="module", autouse=True)
def headless_backend():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def val():
    return {
        name: generate_split(replace(load_config(name), n_val=N_PLOT_SAMPLES), "val")
        for name in REGIMES
    }


def test_style_file_is_the_single_source_of_the_shared_colours():
    assert plotting.STYLE_PATH.is_file()
    assert plotting.SURFACE == plotting.STYLE["figure.facecolor"] == "#fcfcfb"
    roles = (
        plotting.C_TRUTH,
        plotting.C_OBSERVED,
        plotting.C_POPULATION,
        plotting.C_MLE,
        plotting.C_CMLE,
        plotting.C_BAYES,
        plotting.C_POSTERIOR,
    )
    assert len(set(roles)) == len(roles)


def test_dataset_free_figures(model):
    assert isinstance(plotting.plot_intrinsic_spectra(model), Figure)
    assert isinstance(plotting.plot_noise_examples(model), Figure)


def test_regional_noise_examples_differ_only_in_ivar(model):
    fig = plotting.plot_regional_noise_examples(model, boundary=0.5)
    spectra, strips = fig.axes[::2], fig.axes[1::2]  # each spectrum is followed by its IVAR
    assert [ax.get_title(loc="left") for ax in spectra] == [
        "Both halves noisy",
        "First half noisy, second half precise",
        "First half precise, second half noisy",
        "Both halves precise",
    ]
    assert len({ax.get_ylim() for ax in spectra}) == 1
    # The two mixed panels have mirrored IVAR vectors and so the same effective S/N.
    ivar_first, ivar_second = (ax.lines[0].get_ydata() for ax in strips[1:3])
    np.testing.assert_array_equal(ivar_first, ivar_second[::-1])
    assert spectra[1].get_title(loc="right") == spectra[2].get_title(loc="right")
    # One noise draw: where two panels have the same IVAR their observed flux agrees.
    noisy_first, both_noisy = (ax.lines[0].get_ydata() for ax in spectra[:2])
    first_half = model.wavelength < 0.5
    np.testing.assert_array_equal(noisy_first[first_half], both_noisy[first_half])


def test_population_and_noise_figures(model, val):
    regional = val["regional_snr"]
    fig = plotting.plot_intrinsic_population(model, regional.alpha, regional.flux_true, label="x")
    assert isinstance(fig, Figure)
    fig = plotting.plot_noise_distributions(
        model,
        {"Spectrum-dependent": val["variable_snr"], "Wavelength-dependent": regional},
        snr_range=(1.0, 50.0),
    )
    assert len(fig.axes) == 8  # two rows of three panels, plus one colourbar per row


@pytest.mark.parametrize("name", REGIMES)
def test_analytical_and_supplementary_figures(model, val, name):
    dataset = val[name]
    label = f"{name}, validation split"
    for fig in (
        plotting.plot_analytical_estimator(model, dataset, label=label),
        plotting.plot_analytical_posterior(model, dataset, label=label),
        plotting.plot_pixel_noise_residuals(dataset, label=label),
        plotting.plot_posterior_pit(model, dataset, label=label),
    ):
        assert isinstance(fig, Figure)
        # The caption names the regime, the split and the number of spectra.
        assert f"{label}, {N_PLOT_SAMPLES:,} spectra" in fig.get_suptitle()


def test_ivar_response_labels_curves_by_training_range(model):
    fig = plotting.plot_analytical_ivar_response(model, ivar_range=(1.0, 2500.0))
    labels = fig.axes[-1].get_legend_handles_labels()[1]
    assert any("= 26 (within training range)" in label for label in labels)
    assert any("= 2 (very low precision, outside training range)" in label for label in labels)
