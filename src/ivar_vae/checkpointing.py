"""Serialization of models and resumable training state.

An Equinox model can only be reloaded into a matching PyTree, so every file starts with
one line of JSON describing how to rebuild that structure, followed by the serialized
leaves. Files are written to a temporary name and renamed, so an interrupted write
cannot destroy the last valid checkpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import equinox as eqx
import jax.random as jr

from ivar_vae.config import ArchitectureConfig, ModelConfig, build_config, to_plain
from ivar_vae.models import InfoVAE, make_model


def model_spec(
    model: ModelConfig, architecture: ArchitectureConfig, *, n_pixels: int, continuum: float
) -> dict:
    """Everything needed to rebuild the PyTree structure of a model."""
    return {
        "model": to_plain(model),
        "architecture": to_plain(architecture),
        "n_pixels": int(n_pixels),
        "continuum": float(continuum),
    }


def model_from_spec(spec: dict) -> InfoVAE:
    """A freshly initialized model with the structure described by ``spec``."""
    return make_model(
        build_config(ModelConfig, spec["model"], "checkpoint model"),
        build_config(ArchitectureConfig, spec["architecture"], "checkpoint architecture"),
        n_pixels=spec["n_pixels"],
        continuum=spec["continuum"],
        key=jr.PRNGKey(0),
    )


def _structure(spec: dict) -> dict:
    """The parts of a spec that determine the PyTree: layer sizes, not loss settings."""
    model, architecture = spec["model"], spec["architecture"]
    return {
        "input_representation": model["input_representation"],
        "output_representation": model["output_representation"],
        "hidden_dims": list(architecture["hidden_dims"]),
        "latent_dim": architecture["latent_dim"],
        "activation": architecture["activation"],
        "n_pixels": spec["n_pixels"],
    }


def check_compatible(saved: dict, expected: dict, path: str | Path) -> None:
    """Raise if a checkpoint was written for a different network structure."""
    saved_structure, expected_structure = _structure(saved), _structure(expected)
    if saved_structure != expected_structure:
        different = sorted(
            key for key in saved_structure if saved_structure[key] != expected_structure[key]
        )
        raise ValueError(
            f"{path} was saved for a different model configuration; mismatched: "
            + ", ".join(
                f"{k}: {saved_structure[k]!r} != {expected_structure[k]!r}" for k in different
            )
        )


def _write_atomic(path: Path, header: dict, tree) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        f.write((json.dumps(header) + "\n").encode())
        eqx.tree_serialise_leaves(f, tree)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def save_model(path: str | Path, model: InfoVAE, spec: dict) -> None:
    """Save a model together with the specification needed to rebuild it."""
    _write_atomic(Path(path), {"spec": spec}, model)


def read_header(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.readline().decode())


def load_model(path: str | Path, expected_spec: dict | None = None) -> tuple[InfoVAE, dict]:
    """Load a model. With ``expected_spec``, refuse a checkpoint of a different structure."""
    with open(path, "rb") as f:
        spec = json.loads(f.readline().decode())["spec"]
        if expected_spec is not None:
            check_compatible(spec, expected_spec, path)
        model = eqx.tree_deserialise_leaves(f, model_from_spec(spec))
    return model, spec


def save_training_state(
    path: str | Path,
    model: InfoVAE,
    opt_state,
    spec: dict,
    *,
    step: int,
    epoch: int,
    seed: int,
    **extra,
) -> None:
    """Save everything needed to resume a run exactly.

    Random keys are derived from ``(seed, step)`` and ``(seed, epoch)`` rather than
    carried along, so these three integers are the complete random state, including the
    order of every future minibatch.
    """
    header = {"spec": spec, "step": int(step), "epoch": int(epoch), "seed": int(seed), **extra}
    _write_atomic(Path(path), header, (model, opt_state))


def load_training_state(path: str | Path, optimizer, expected_spec: dict):
    """Load ``(model, opt_state, header)``; ``header`` holds step, epoch and seed."""
    with open(path, "rb") as f:
        header = json.loads(f.readline().decode())
        check_compatible(header["spec"], expected_spec, path)
        skeleton = model_from_spec(header["spec"])
        opt_skeleton = optimizer.init(eqx.filter(skeleton, eqx.is_inexact_array))
        model, opt_state = eqx.tree_deserialise_leaves(f, (skeleton, opt_skeleton))
    return model, opt_state, header
