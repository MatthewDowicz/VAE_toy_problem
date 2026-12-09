"""Data structures shared across the package.

The split between :class:`TrainBatch` and :class:`EvalBatch` is deliberate. A training
step only ever receives a ``TrainBatch``, which has no field for the noiseless spectrum
or the intrinsic parameter, so a network cannot be trained on them by accident.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


class TrainBatch(NamedTuple):
    """Everything a training step may see: noisy flux and its inverse variance."""

    flux_obs: Any  # (..., n_pixels)
    ivar: Any  # (..., n_pixels), finite and positive


class EvalBatch(NamedTuple):
    """Observations plus the ground truth, for validation and testing only."""

    flux_obs: Any  # (..., n_pixels)
    ivar: Any  # (..., n_pixels), finite and positive
    flux_true: Any  # (..., n_pixels)
    alpha: Any  # (...,)
    sample_id: Any  # (...,)


class DecoderOutput(NamedTuple):
    """Physical flux and, for IVAR-reconstructing models, normalized IVAR predictions.

    ``log_norm_ivar`` is shared by Models E and F for evaluation. Model F also exposes
    its two native output channels, ``weighted_flux`` and ``norm_ivar``, for training.
    """

    flux: Any  # (..., n_pixels)
    log_norm_ivar: Any | None = None  # (..., n_pixels)
    weighted_flux: Any | None = None  # (..., n_pixels), continuum-subtracted flux times norm_ivar
    norm_ivar: Any | None = None  # (..., n_pixels), w / mean_train_ivar


@dataclass(frozen=True)
class Normalization:
    """Constants fixed from the training split and reused unchanged everywhere else.

    ``mean_train_ivar`` is the mean IVAR over every pixel of every training spectrum.
    It is 1 for the noiseless dataset, whose reconstruction objective is plain MSE.
    """

    mean_train_ivar: float
    continuum: float = 1.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.mean_train_ivar) and self.mean_train_ivar > 0):
            raise ValueError(
                f"mean_train_ivar must be finite and positive, got {self.mean_train_ivar}"
            )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> Normalization:
        return cls(**json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Dataset:
    """One split of a synthetic dataset. Floating-point arrays are float64."""

    wavelength: np.ndarray  # (n_pixels,)
    flux_true: np.ndarray  # (N, n_pixels) - validation/evaluation only
    flux_obs: np.ndarray  # (N, n_pixels)
    ivar: np.ndarray  # (N, n_pixels); +inf in the clean regime
    alpha: np.ndarray  # (N,) - validation/evaluation only
    snr: np.ndarray  # (N, 1), or (N, 2) in the regional regime; +inf when clean
    sample_id: np.ndarray  # (N,) int64, unique across splits

    def __len__(self) -> int:
        return self.flux_obs.shape[0]

    def arrays(self) -> dict[str, np.ndarray]:
        """The stored arrays by name, without copying."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @property
    def is_noiseless(self) -> bool:
        return bool(np.all(np.isinf(self.ivar)))

    def finite_ivar(self) -> np.ndarray:
        """IVAR with the noiseless regime's ``+inf`` replaced by unit weights.

        Noiseless observations have no physical IVAR; unit weights make every weighted
        objective reduce to plain MSE there.
        """
        if self.is_noiseless:
            return np.ones_like(self.flux_obs)
        return self.ivar

    def train_batch(self, dtype=np.float32) -> TrainBatch:
        """The whole split as a training batch: observations and IVAR, nothing else."""
        return TrainBatch(
            flux_obs=np.asarray(self.flux_obs, dtype=dtype),
            ivar=np.asarray(self.finite_ivar(), dtype=dtype),
        )

    def eval_batch(self, dtype=np.float32) -> EvalBatch:
        """The whole split with its ground truth, for evaluation."""
        return EvalBatch(
            flux_obs=np.asarray(self.flux_obs, dtype=dtype),
            ivar=np.asarray(self.finite_ivar(), dtype=dtype),
            flux_true=self.flux_true,
            alpha=self.alpha,
            sample_id=self.sample_id,
        )

    def take(self, indices: np.ndarray) -> Dataset:
        """The rows at ``indices``, in that order."""
        return Dataset(
            **{
                name: array if name == "wavelength" else array[indices]
                for name, array in self.arrays().items()
            }
        )
