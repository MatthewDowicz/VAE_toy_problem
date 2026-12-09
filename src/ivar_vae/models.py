"""One configurable Equinox InfoVAE for all ablation models.

The models share the hidden architecture and the latent dimension. They differ in
what the encoder receives and what the decoder predicts, which changes only the sizes
of the first encoder layer and the last decoder layer.

The network is told nothing about the two-Gaussian family: the decoder predicts a free
flux vector, not alpha, and nothing constrains it to the intrinsic manifold.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from ivar_vae.config import ArchitectureConfig, ModelConfig
from ivar_vae.representations import input_size, output_size, split_decoder_output
from ivar_vae.types import DecoderOutput

ACTIVATIONS = {
    "silu": jax.nn.silu,
    "relu": jax.nn.relu,
    "gelu": jax.nn.gelu,
    "tanh": jnp.tanh,
}

# The encoder's log-variance is confined to this range, far wider than any posterior
# the problem calls for, so that exp() can neither overflow nor underflow early in
# training. Standard deviations from 4.5e-5 to 12 remain representable.
LOGVAR_MIN, LOGVAR_MAX = -20.0, 5.0


class MLP(eqx.Module):
    """Fully connected network with a linear output layer."""

    layers: tuple[eqx.nn.Linear, ...]
    activation: str = eqx.field(static=True)

    def __init__(self, in_size: int, hidden_dims: tuple[int, ...], out_size: int, activation, key):
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}")
        sizes = (in_size, *hidden_dims, out_size)
        keys = jr.split(key, len(sizes) - 1)
        self.layers = tuple(
            eqx.nn.Linear(a, b, key=k) for a, b, k in zip(sizes[:-1], sizes[1:], keys, strict=True)
        )
        self.activation = activation

    def __call__(self, x):
        activation = ACTIVATIONS[self.activation]
        for layer in self.layers[:-1]:
            x = activation(layer(x))
        return self.layers[-1](x)


class VAEOutput(NamedTuple):
    prediction: DecoderOutput
    mean: jax.Array
    logvar: jax.Array
    latent: jax.Array


class InfoVAE(eqx.Module):
    """Encoder ``q(z | x)`` and decoder ``D(z)`` for a single spectrum; batch with ``vmap``."""

    encoder: MLP
    decoder: MLP
    n_pixels: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)
    input_representation: str = eqx.field(static=True)
    output_representation: str = eqx.field(static=True)
    continuum: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        n_pixels: int,
        input_representation: str,
        output_representation: str,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        latent_dim: int = 4,
        activation: str = "silu",
        continuum: float = 1.0,
        key,
    ):
        encoder_key, decoder_key = jr.split(key)
        self.encoder = MLP(
            input_size(input_representation, n_pixels),
            tuple(hidden_dims),
            2 * latent_dim,
            activation,
            encoder_key,
        )
        self.decoder = MLP(
            latent_dim,
            tuple(reversed(hidden_dims)),
            output_size(output_representation, n_pixels),
            activation,
            decoder_key,
        )
        self.n_pixels = n_pixels
        self.latent_dim = latent_dim
        self.input_representation = input_representation
        self.output_representation = output_representation
        self.continuum = float(continuum)

    def encode(self, x):
        """Posterior mean and log-variance of the latent, each of shape ``(latent_dim,)``."""
        hidden = self.encoder(x)
        mean, logvar = hidden[: self.latent_dim], hidden[self.latent_dim :]
        return mean, jnp.clip(logvar, LOGVAR_MIN, LOGVAR_MAX)

    @staticmethod
    def sample_latent(mean, logvar, key):
        """One reparameterized draw, ``z = mean + exp(logvar / 2) * eps``."""
        return mean + jnp.exp(0.5 * logvar) * jr.normal(key, mean.shape)

    def decode(self, z) -> DecoderOutput:
        """Predict the spectrum and any IVAR channels for one latent."""
        return split_decoder_output(self.decoder(z), self.output_representation, self.continuum)

    def __call__(self, x, *, key) -> VAEOutput:
        """One stochastic reconstruction: encode, sample a latent, decode it."""
        mean, logvar = self.encode(x)
        latent = self.sample_latent(mean, logvar, key)
        return VAEOutput(self.decode(latent), mean, logvar, latent)


def make_model(
    model: ModelConfig,
    architecture: ArchitectureConfig,
    *,
    n_pixels: int,
    continuum: float = 1.0,
    key,
) -> InfoVAE:
    """Build the network for one model configuration."""
    return InfoVAE(
        n_pixels=n_pixels,
        input_representation=model.input_representation,
        output_representation=model.output_representation,
        hidden_dims=architecture.hidden_dims,
        latent_dim=architecture.latent_dim,
        activation=architecture.activation,
        continuum=continuum,
        key=key,
    )


def parameter_count(model: eqx.Module) -> int:
    """Number of trainable parameters."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return int(sum(leaf.size for leaf in leaves))
