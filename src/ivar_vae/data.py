"""Intrinsic spectra, observational noise, IVAR and dataset generation.

The intrinsic family is a unit continuum plus two Gaussian emission lines sharing a
fixed total amplitude budget::

    F_true(lambda; alpha) = continuum + A * [alpha * G1(lambda) + (1 - alpha) * G2(lambda)]

which is linear in the single intrinsic parameter, ``F_true = b + alpha * d``.

Observations add independent Gaussian noise with known inverse variance ``w``::

    F_obs = F_true + eps / sqrt(w),    eps ~ N(0, 1)

``flux_true`` and ``alpha`` are stored for validation and evaluation only. They must
never enter a training objective.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from ivar_vae.config import DataConfig
from ivar_vae.types import Dataset, Normalization

__all__ = [
    "SAMPLE_ID_STRIDE",
    "SPLITS",
    "Dataset",
    "SpectralModel",
    "conflicting_line_spectrum",
    "dataset_checksum",
    "generate_dataset",
    "generate_split",
    "load_data_config",
    "load_dataset",
    "load_metadata",
    "load_normalization",
    "load_split",
    "regional_ivar",
    "save_dataset",
    "write_dataset_dir",
]

SPLITS = ("train", "val", "test")

# sample_id = split index * stride + row, so identifiers never collide across splits
# and a split's identifiers do not depend on the size of any other split.
SAMPLE_ID_STRIDE = 1_000_000_000

# Independent random streams. Each (split, stream) pair gets its own generator, so
# alpha and the unit-normal noise draws are identical across noise regimes that share
# a data_seed: the regimes differ only in the noise level applied to the same draws.
_STREAMS = ("alpha", "snr", "noise")


def _rng(seed: int, split: str, stream: str) -> np.random.Generator:
    spawn_key = (SPLITS.index(split), _STREAMS.index(stream))
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=spawn_key))


@dataclass(frozen=True)
class SpectralModel:
    """The known intrinsic spectral family, ``F_true = b + alpha * d``."""

    wavelength: np.ndarray  # (n_pixels,)
    g1: np.ndarray  # (n_pixels,) first line profile, unit peak
    g2: np.ndarray  # (n_pixels,) second line profile, unit peak
    continuum: float
    amplitude: float
    line_width: float
    line_centers: tuple[float, float]

    @classmethod
    def from_config(cls, config: DataConfig) -> SpectralModel:
        wavelength = np.linspace(*config.wavelength_range, config.n_pixels)
        mu1, mu2 = config.line_centers
        s = config.line_width
        return cls(
            wavelength=wavelength,
            g1=np.exp(-0.5 * ((wavelength - mu1) / s) ** 2),
            g2=np.exp(-0.5 * ((wavelength - mu2) / s) ** 2),
            continuum=config.continuum,
            amplitude=config.amplitude,
            line_width=s,
            line_centers=(mu1, mu2),
        )

    @property
    def baseline(self) -> np.ndarray:
        """``b``: the spectrum at alpha = 0."""
        return self.continuum + self.amplitude * self.g2

    @property
    def direction(self) -> np.ndarray:
        """``d``: the change in the spectrum per unit alpha."""
        return self.amplitude * (self.g1 - self.g2)

    @property
    def pixel_width(self) -> float:
        return float(self.wavelength[1] - self.wavelength[0])

    @property
    def total_line_flux(self) -> float:
        """Analytical integrated emission-line flux, ``A * sqrt(2 pi) * s``."""
        return float(self.amplitude * np.sqrt(2.0 * np.pi) * self.line_width)

    def flux(self, alpha: np.ndarray | float) -> np.ndarray:
        """Noiseless spectra for ``alpha`` of shape ``(...)``; returns ``(..., n_pixels)``."""
        alpha = np.asarray(alpha, dtype=float)
        return self.baseline + alpha[..., None] * self.direction

    def window_masks(
        self,
        boundary: float | None = None,
        windows: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """Pixel membership of the two line windows, shape ``(2, n_pixels)`` of 0 and 1.

        By default the windows are the two sides of ``boundary`` (the centre of the grid
        unless given). An explicit window ``(lo, hi)`` is half-open, ``lo <= x < hi``,
        except that it includes the last pixel of the grid when ``hi`` reaches it.
        """
        x = self.wavelength
        if windows is None:
            if boundary is None:
                boundary = 0.5 * (x[0] + x[-1])
            first = x < boundary
            return np.stack([first, ~first]).astype(float)
        if boundary is not None:
            raise ValueError("give either boundary or windows, not both")
        masks = [(x >= lo) & ((x < hi) | ((hi >= x[-1]) & (x == x[-1]))) for lo, hi in windows]
        return np.stack(masks).astype(float)

    def line_fluxes(
        self,
        flux: np.ndarray,
        boundary: float | None = None,
        windows: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """Integrated continuum-subtracted flux in the two line windows.

        Returns ``(..., 2)`` holding ``(L1, L2)``, measured from ``flux`` itself over two
        fixed windows (see :meth:`window_masks`). To test flux conservation, divide by
        the fixed ``total_line_flux`` rather than by the measured ``L1 + L2``, which
        would enforce conservation by construction.
        """
        excess = (np.asarray(flux) - self.continuum) * self.pixel_width
        return excess @ self.window_masks(boundary, windows).T


def regional_ivar(
    wavelength: np.ndarray, w1: np.ndarray | float, w2: np.ndarray | float, boundary: float
) -> np.ndarray:
    """IVAR equal to ``w1`` below ``boundary`` and ``w2`` at or above it.

    ``w1`` and ``w2`` broadcast against each other; returns ``(..., n_pixels)``.
    """
    w1, w2 = np.broadcast_arrays(np.asarray(w1, dtype=float), np.asarray(w2, dtype=float))
    return np.where(wavelength < boundary, w1[..., None], w2[..., None])


def conflicting_line_spectrum(
    model: SpectralModel, alpha_line1: float, alpha_line2: float, boundary: float
) -> np.ndarray:
    """A noiseless profile whose two lines imply different values of alpha.

    Below ``boundary`` it follows the intrinsic family at ``alpha_line1``, above it at
    ``alpha_line2``. Unless the two agree it lies off the intrinsic manifold; it is the
    fixed probe for the IVAR sensitivity test.
    """
    first = model.wavelength < boundary
    return np.where(first, model.flux(alpha_line1), model.flux(alpha_line2))


def _sample_snr(config: DataConfig, n: int, rng: np.random.Generator) -> np.ndarray:
    """Continuum S/N per spectrum: ``(n, 2)`` in the regional regime, else ``(n, 1)``."""
    if config.noise_regime == "clean":
        return np.full((n, 1), np.inf)
    if config.noise_regime == "constant":
        return np.full((n, 1), config.snr_fixed)
    n_regions = 2 if config.noise_regime == "regional" else 1
    lo, hi = config.snr_range
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=(n, n_regions)))


def generate_split(config: DataConfig, split: str) -> Dataset:
    """Generate one split deterministically from ``config.data_seed``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    model = SpectralModel.from_config(config)
    n = config.n_samples(split)

    alpha = _rng(config.data_seed, split, "alpha").uniform(*config.alpha_range, size=n)
    flux_true = model.flux(alpha)

    # The noise level is drawn from its own stream, independently of alpha, so that
    # IVAR carries no information about the intrinsic population.
    snr = _sample_snr(config, n, _rng(config.data_seed, split, "snr"))
    # S/N is defined relative to the continuum: S = continuum / sigma.
    w = (snr / config.continuum) ** 2
    if config.noise_regime == "regional":
        ivar = regional_ivar(model.wavelength, w[:, 0], w[:, 1], config.region_boundary)
    else:
        ivar = np.broadcast_to(w, flux_true.shape).copy()

    eps = _rng(config.data_seed, split, "noise").standard_normal(flux_true.shape)
    flux_obs = flux_true + eps / np.sqrt(ivar)

    return Dataset(
        wavelength=model.wavelength,
        flux_true=flux_true,
        flux_obs=flux_obs,
        ivar=ivar,
        alpha=alpha,
        snr=snr,
        sample_id=SPLITS.index(split) * SAMPLE_ID_STRIDE + np.arange(n, dtype=np.int64),
    )


def generate_dataset(config: DataConfig) -> dict[str, Dataset]:
    """Generate the train, validation and test splits."""
    return {split: generate_split(config, split) for split in SPLITS}


def dataset_checksum(dataset: Dataset) -> str:
    """SHA-256 over every array, for recording exactly which data a run used."""
    digest = hashlib.sha256()
    for name, array in dataset.arrays().items():
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **dataset.arrays())


def load_dataset(path: str | Path) -> Dataset:
    names = set(Dataset.__dataclass_fields__)
    with np.load(path) as archive:
        return Dataset(**{name: archive[name] for name in archive.files if name in names})


def compute_normalization(config: DataConfig, train: Dataset) -> Normalization:
    """Normalization constants, from the training split only."""
    mean_ivar = 1.0 if train.is_noiseless else float(np.mean(train.ivar))
    return Normalization(mean_train_ivar=mean_ivar, continuum=config.continuum)


def write_dataset_dir(
    config: DataConfig, out_dir: str | Path, splits: tuple[str, ...] = SPLITS
) -> dict:
    """Generate ``splits`` and save them with everything needed to reuse them exactly.

    Writes ``<split>.npz`` (the dataset arrays plus the line profiles ``g1`` and
    ``g2``), ``config.yaml``, ``normalization.json`` and ``metadata.json``. Every model
    is meant to read these saved observations rather than regenerate its own.
    """
    if "train" not in splits:
        raise ValueError("the training split is required: it defines the normalization")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SpectralModel.from_config(config)

    metadata = {
        "name": config.name,
        "version": config.version,
        "data_seed": config.data_seed,
        "config": asdict(config),
        "splits": {},
    }
    for split in splits:
        dataset = generate_split(config, split)
        np.savez(out_dir / f"{split}.npz", **dataset.arrays(), g1=model.g1, g2=model.g2)
        metadata["splits"][split] = {"n": len(dataset), "sha256": dataset_checksum(dataset)}
        if split == "train":
            normalization = compute_normalization(config, dataset)

    normalization.to_json(out_dir / "normalization.json")
    metadata["normalization"] = asdict(normalization)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(_plain(asdict(config)), sort_keys=False))
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def _plain(value):
    """Tuples to lists, so the YAML dump round-trips through ``DataConfig.from_yaml``."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def load_metadata(dataset_dir: str | Path) -> dict:
    return json.loads((Path(dataset_dir) / "metadata.json").read_text())


def load_data_config(dataset_dir: str | Path) -> DataConfig:
    return DataConfig.from_yaml(Path(dataset_dir) / "config.yaml")


def load_normalization(dataset_dir: str | Path) -> Normalization:
    return Normalization.from_json(Path(dataset_dir) / "normalization.json")


def load_split(dataset_dir: str | Path, split: str, verify: bool = True) -> Dataset:
    """Load one saved split, checking it against the checksum recorded when it was written."""
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run scripts/generate_data.py first")
    dataset = load_dataset(path)
    if verify:
        recorded = load_metadata(dataset_dir)["splits"][split]["sha256"]
        actual = dataset_checksum(dataset)
        if actual != recorded:
            raise ValueError(
                f"{path} does not match its recorded checksum ({actual[:12]} != {recorded[:12]})"
            )
    return dataset
