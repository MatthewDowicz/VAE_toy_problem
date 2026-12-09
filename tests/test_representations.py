from __future__ import annotations

import numpy as np
import pytest

from ivar_vae import representations as rep
from ivar_vae.types import DecoderOutput

N = 256
MEAN_IVAR = 300.0


@pytest.fixture
def spectra():
    rng = np.random.default_rng(0)
    flux = 1.0 + rng.normal(size=(3, N))
    ivar = rng.uniform(1.0, 2500.0, size=(3, N))
    return flux.astype(np.float32), ivar.astype(np.float32)


def test_flux_centering_roundtrip(spectra):
    flux, ivar = spectra
    x = rep.prepare_input(flux, ivar, "flux", MEAN_IVAR)
    np.testing.assert_allclose(np.asarray(x) + 1.0, flux, atol=1e-6)


def test_flux_input_shape(spectra):
    flux, ivar = spectra
    assert rep.prepare_input(flux, ivar, "flux", MEAN_IVAR).shape == (3, N)
    assert rep.input_size("flux", N) == N


@pytest.mark.parametrize("representation", ["flux_ivar", "weighted_flux_ivar"])
def test_ivar_input_shape(spectra, representation):
    flux, ivar = spectra
    assert rep.prepare_input(flux, ivar, representation, MEAN_IVAR).shape == (3, 2 * N)
    assert rep.input_size(representation, N) == 2 * N


def test_weighted_flux_roundtrip(spectra):
    """With strictly positive IVAR the weighted input determines the flux."""
    flux, ivar = spectra
    x = rep.prepare_input(flux, ivar, "weighted_flux_ivar", MEAN_IVAR)
    np.testing.assert_allclose(rep.flux_from_weighted_input(x), flux, rtol=1e-4, atol=1e-5)


def test_flux_only_ivar_invariance(spectra):
    """A flux-only input does not depend on IVAR or on its normalization at all."""
    flux, ivar = spectra
    reference = np.asarray(rep.prepare_input(flux, ivar, "flux", MEAN_IVAR))
    np.testing.assert_array_equal(rep.prepare_input(flux, 1000.0 * ivar, "flux", 7.0), reference)
    np.testing.assert_array_equal(rep.prepare_input(flux, None, "flux", None), reference)


@pytest.mark.parametrize("representation", ["flux_ivar", "weighted_flux_ivar"])
def test_global_normalization(spectra, representation):
    """IVAR is divided by one constant for every spectrum, never by its own mean."""
    flux, ivar = spectra
    x = np.asarray(rep.prepare_input(flux, ivar, representation, MEAN_IVAR))
    np.testing.assert_allclose(x[:, N:], ivar / MEAN_IVAR, rtol=1e-6)
    per_spectrum = ivar / ivar.mean(axis=1, keepdims=True)
    assert not np.allclose(x[:, N:], per_spectrum, rtol=1e-3)
    # A spectrum measured twice as precisely keeps that information in its input.
    doubled = np.asarray(rep.prepare_input(flux, 2.0 * ivar, representation, MEAN_IVAR))
    np.testing.assert_allclose(doubled[:, N:], 2.0 * x[:, N:], rtol=1e-6)


def test_negative_flux_preserved():
    flux = np.array([[-2.5, 0.0, 1.0, 3.0]], dtype=np.float32)
    ivar = np.ones_like(flux)
    for representation in ("flux", "flux_ivar"):
        x = np.asarray(rep.prepare_input(flux, ivar, representation, 1.0))
        np.testing.assert_allclose(x[:, :4], flux - 1.0)
    assert np.asarray(rep.prepare_input(flux, ivar, "weighted_flux_ivar", 1.0))[0, 0] == -3.5


def test_split_decoder_output():
    raw = np.arange(8, dtype=np.float32)
    flux_only = rep.split_decoder_output(raw, "flux")
    np.testing.assert_allclose(flux_only.flux, raw + 1.0)
    assert flux_only.log_norm_ivar is None
    joint = rep.split_decoder_output(raw, "weighted_flux_ivar")
    np.testing.assert_allclose(joint.flux, raw[:4] + 1.0)
    np.testing.assert_allclose(joint.log_norm_ivar, raw[4:])
    assert rep.output_size("flux", 4) == 4 and rep.output_size("weighted_flux_ivar", 4) == 8


def test_joint_output_roundtrip(spectra):
    """Model E's output maps to physical (F w, w) and back to flux and positive IVAR."""
    flux, ivar = spectra
    prediction = DecoderOutput(flux=flux, log_norm_ivar=np.log(ivar / MEAN_IVAR))
    np.testing.assert_allclose(rep.predicted_ivar(prediction, MEAN_IVAR), ivar, rtol=1e-5)
    weighted_flux, predicted = rep.joint_output(prediction, MEAN_IVAR)
    np.testing.assert_allclose(weighted_flux, flux * ivar, rtol=1e-4)
    assert np.all(np.asarray(predicted) > 0)
    # In encoder coordinates it is exactly the weighted_flux_ivar input of the same spectrum.
    as_input = rep.joint_output_as_input(prediction)
    expected = rep.prepare_input(flux, ivar, "weighted_flux_ivar", MEAN_IVAR)
    np.testing.assert_allclose(as_input, expected, rtol=1e-4, atol=1e-5)


def test_weighted_output_retains_both_channels_when_flux_division_is_guarded():
    raw = np.array([[0.04, -0.02, -1000.0, 0.0]], dtype=np.float32)
    prediction = rep.split_decoder_output(raw, "weighted_flux_norm_ivar")
    floor = rep.FLUX_RECOVERY_IVAR_FLOOR
    assert 0 < prediction.norm_ivar[0, 0] < floor
    np.testing.assert_allclose(prediction.norm_ivar[0, 1], np.log(2.0))
    np.testing.assert_allclose(prediction.flux[0], [1 + 0.04 / floor, 1 - 0.02 / np.log(2.0)])
    as_input = rep.joint_output_as_input(prediction)
    np.testing.assert_array_equal(as_input[:, :2], raw[:, :2])
    np.testing.assert_array_equal(as_input[:, 2:], prediction.norm_ivar)
    np.testing.assert_allclose(
        rep.predicted_ivar(prediction, MEAN_IVAR), prediction.norm_ivar * MEAN_IVAR
    )


def test_ivar_prediction_requires_a_joint_model():
    with pytest.raises(ValueError, match="does not predict IVAR"):
        rep.predicted_ivar(DecoderOutput(flux=np.ones(4)), MEAN_IVAR)


def test_unknown_representations_are_rejected(spectra):
    flux, ivar = spectra
    with pytest.raises(ValueError):
        rep.prepare_input(flux, ivar, "log_flux", MEAN_IVAR)
    with pytest.raises(ValueError):
        rep.input_size("log_flux", N)
    with pytest.raises(ValueError):
        rep.split_decoder_output(flux, "ivar_only")
