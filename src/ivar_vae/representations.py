"""How flux and inverse variance are presented to an encoder and read from a decoder.

Notation: ``x = F_obs - continuum`` is the continuum-subtracted flux and
``w~ = w / mean_train_ivar`` the globally normalized inverse variance. The
normalization constant comes from the training split alone and is reused unchanged for
validation, testing and the sensitivity experiments. IVAR is never normalized per
spectrum, which would discard the absolute measurement precision.

===================== ============================ ==========
input representation  encoder input                size
===================== ============================ ==========
``flux``              ``x``                        n_pixels
``flux_ivar``         ``concat(x, w~)``            2 n_pixels
``weighted_flux_ivar````concat(x * w~, w~)``       2 n_pixels
===================== ============================ ==========
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ivar_vae.config import INPUT_REPRESENTATIONS, OUTPUT_REPRESENTATIONS
from ivar_vae.types import DecoderOutput

# Model F uses this denominator floor only when recovering physical flux. It is below
# the regional dataset's minimum normalized IVAR (approximately 0.00314).
FLUX_RECOVERY_IVAR_FLOOR = 1e-3


def input_size(representation: str, n_pixels: int) -> int:
    if representation not in INPUT_REPRESENTATIONS:
        raise ValueError(f"unknown input representation {representation!r}")
    return n_pixels if representation == "flux" else 2 * n_pixels


def output_size(representation: str, n_pixels: int) -> int:
    if representation not in OUTPUT_REPRESENTATIONS:
        raise ValueError(f"unknown output representation {representation!r}")
    return n_pixels if representation == "flux" else 2 * n_pixels


def weighted_flux_channels(flux_obs, ivar, mean_train_ivar: float, continuum=1.0):
    """Weighted continuum-subtracted flux and globally normalized observed IVAR."""
    w = ivar / mean_train_ivar
    return (flux_obs - continuum) * w, w


def prepare_input(flux_obs, ivar, representation: str, mean_train_ivar: float, continuum=1.0):
    """Encoder input for one spectrum or a batch, shape ``(..., input_size)``.

    The same function is used in training and in every evaluation.
    """
    if representation == "flux":
        # Returned before IVAR or its normalization is touched: a flux-only encoder
        # receives nothing that depends on the measurement uncertainties.
        return flux_obs - continuum
    if representation == "flux_ivar":
        return jnp.concatenate([flux_obs - continuum, ivar / mean_train_ivar], axis=-1)
    if representation == "weighted_flux_ivar":
        return jnp.concatenate(
            weighted_flux_channels(flux_obs, ivar, mean_train_ivar, continuum), axis=-1
        )
    raise ValueError(f"unknown input representation {representation!r}")


def split_decoder_output(raw, representation: str, continuum=1.0) -> DecoderOutput:
    """Decode physical flux and expose the native IVAR channels for Models E and F."""
    if representation == "flux":
        return DecoderOutput(flux=continuum + raw)
    if representation == "weighted_flux_ivar":
        n_pixels = raw.shape[-1] // 2
        return DecoderOutput(
            flux=continuum + raw[..., :n_pixels], log_norm_ivar=raw[..., n_pixels:]
        )
    if representation == "weighted_flux_norm_ivar":
        weighted_flux, ivar_logits = jnp.split(raw, 2, axis=-1)
        # The small offset keeps softplus strictly positive even after underflow.
        norm_ivar = jax.nn.softplus(ivar_logits) + jnp.finfo(raw.dtype).tiny
        flux = continuum + weighted_flux / jnp.maximum(norm_ivar, FLUX_RECOVERY_IVAR_FLOOR)
        return DecoderOutput(flux, jnp.log(norm_ivar), weighted_flux, norm_ivar)
    raise ValueError(f"unknown output representation {representation!r}")


def predicted_ivar(prediction: DecoderOutput, mean_train_ivar: float):
    """Physical IVAR predicted by an IVAR-reconstructing model."""
    if prediction.norm_ivar is not None:
        return mean_train_ivar * prediction.norm_ivar
    if prediction.log_norm_ivar is None:
        raise ValueError("this model does not predict IVAR")
    return mean_train_ivar * jnp.exp(prediction.log_norm_ivar)


def joint_output(prediction: DecoderOutput, mean_train_ivar: float):
    """The recovered physical flux times physical IVAR, and physical IVAR."""
    ivar = predicted_ivar(prediction, mean_train_ivar)
    return prediction.flux * ivar, ivar


def joint_output_as_input(prediction: DecoderOutput, continuum=1.0):
    """The joint output in the coordinates of the ``weighted_flux_ivar`` encoder input."""
    if prediction.norm_ivar is not None:
        return jnp.concatenate([prediction.weighted_flux, prediction.norm_ivar], axis=-1)
    if prediction.log_norm_ivar is None:
        raise ValueError("this model does not predict IVAR")
    w = jnp.exp(prediction.log_norm_ivar)
    return jnp.concatenate([(prediction.flux - continuum) * w, w], axis=-1)


def flux_from_weighted_input(encoder_input, continuum=1.0):
    """Invert the ``weighted_flux_ivar`` input back to flux; needs strictly positive IVAR."""
    n_pixels = encoder_input.shape[-1] // 2
    return continuum + encoder_input[..., :n_pixels] / encoder_input[..., n_pixels:]
