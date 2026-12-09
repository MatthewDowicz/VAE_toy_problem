"""Typed, validated experiment configurations."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

NoiseRegime = Literal["clean", "constant", "spectrum", "regional"]
SnrDistribution = Literal["none", "fixed", "log_uniform"]

# The S/N distribution each noise regime requires.
_REGIME_SNR_DISTRIBUTION: dict[str, str] = {
    "clean": "none",
    "constant": "fixed",
    "spectrum": "log_uniform",
    "regional": "log_uniform",
}


@dataclass(frozen=True)
class DataConfig:
    """Intrinsic spectral family, observational noise model and split sizes."""

    name: str
    version: str = "v1"

    # Intrinsic spectral model
    n_pixels: int = 256
    wavelength_range: tuple[float, float] = (0.0, 1.0)
    continuum: float = 1.0
    line_centers: tuple[float, float] = (0.30, 0.70)
    line_width: float = 0.025
    amplitude: float = 1.0

    # Intrinsic population
    alpha_distribution: Literal["uniform"] = "uniform"
    alpha_range: tuple[float, float] = (0.0, 1.0)

    # Observational noise
    noise_regime: NoiseRegime = "regional"
    snr_distribution: SnrDistribution = "log_uniform"
    snr_range: tuple[float, float] | None = (1.0, 50.0)
    snr_fixed: float | None = None
    region_boundary: float = 0.5

    # Split sizes and reproducibility
    n_train: int = 50_000
    n_val: int = 10_000
    n_test: int = 10_000
    data_seed: int = 42

    def __post_init__(self) -> None:
        # YAML gives lists; store tuples so the config stays hashable.
        for name in ("wavelength_range", "line_centers", "alpha_range", "snr_range"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(float(v) for v in value))

        if self.n_pixels < 2:
            raise ValueError(f"n_pixels must be at least 2, got {self.n_pixels}")
        lo, hi = self.wavelength_range
        if not lo < hi:
            raise ValueError(f"wavelength_range must be increasing, got {self.wavelength_range}")
        if len(self.line_centers) != 2:
            raise ValueError(f"exactly two line_centers are required, got {self.line_centers}")
        if self.line_width <= 0:
            raise ValueError(f"line_width must be positive, got {self.line_width}")
        if self.continuum <= 0:
            raise ValueError(f"continuum must be positive, got {self.continuum}")
        if self.alpha_distribution != "uniform":
            raise ValueError(f"unsupported alpha_distribution {self.alpha_distribution!r}")
        if not self.alpha_range[0] < self.alpha_range[1]:
            raise ValueError(f"alpha_range must be increasing, got {self.alpha_range}")

        if self.noise_regime not in _REGIME_SNR_DISTRIBUTION:
            raise ValueError(f"unknown noise_regime {self.noise_regime!r}")
        expected = _REGIME_SNR_DISTRIBUTION[self.noise_regime]
        if self.snr_distribution != expected:
            raise ValueError(
                f"noise_regime {self.noise_regime!r} requires snr_distribution {expected!r}, "
                f"got {self.snr_distribution!r}"
            )
        if self.snr_distribution == "fixed":
            if self.snr_fixed is None or self.snr_fixed <= 0:
                raise ValueError(f"snr_fixed must be positive, got {self.snr_fixed}")
        if self.snr_distribution == "log_uniform":
            if self.snr_range is None or not 0 < self.snr_range[0] <= self.snr_range[1]:
                raise ValueError(f"snr_range must be positive and ordered, got {self.snr_range}")
        if self.noise_regime == "regional" and not lo < self.region_boundary < hi:
            raise ValueError(
                f"region_boundary {self.region_boundary} lies outside {self.wavelength_range}"
            )

        for name in ("n_train", "n_val", "n_test"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> DataConfig:
        """Load a data config, rejecting keys that are not fields of the dataclass."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown keys in {path}: {unknown}")
        return cls(**raw)

    def n_samples(self, split: str) -> int:
        return {"train": self.n_train, "val": self.n_val, "test": self.n_test}[split]

    @property
    def ivar_range(self) -> tuple[float, float]:
        """The range IVAR is drawn from: ``(S / continuum)^2`` over the sampled S/N."""
        if self.snr_distribution == "log_uniform":
            lo, hi = self.snr_range
        elif self.snr_distribution == "fixed":
            lo = hi = self.snr_fixed
        else:
            return (float("inf"), float("inf"))
        return ((lo / self.continuum) ** 2, (hi / self.continuum) ** 2)


# --------------------------------------------------------------------------------------
# Generic loading of nested, frozen configuration dataclasses
# --------------------------------------------------------------------------------------


def _freeze(value):
    """Lists to tuples, recursively, so configurations stay hashable."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _coerce(value, target):
    """Accept ``1e-4`` (which YAML reads as a string) and integers where floats are meant."""
    if target is float or target == (float | None):
        return None if value is None else float(value)
    if target is int or target == (int | None):
        if value is None:
            return None
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"expected an integer, got {value!r}")
        return int(value)
    return _freeze(value)


def build_config(cls, raw: dict | None, where: str = "config"):
    """Build a (possibly nested) configuration dataclass, rejecting unknown keys."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown keys in {where}: {unknown}")
    kwargs = {}
    for name, value in raw.items():
        target = hints[name]
        if dataclasses.is_dataclass(target):
            kwargs[name] = build_config(target, value, f"{where}.{name}")
        else:
            kwargs[name] = _coerce(value, target)
    return cls(**kwargs)


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def to_plain(value):
    """A configuration as plain dicts and lists, ready for YAML or JSON."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    return value


# --------------------------------------------------------------------------------------
# Model, training and run configuration
# --------------------------------------------------------------------------------------

INPUT_REPRESENTATIONS = ("flux", "flux_ivar", "weighted_flux_ivar")
OUTPUT_REPRESENTATIONS = ("flux", "weighted_flux_ivar", "weighted_flux_norm_ivar")
RECONSTRUCTION_LOSSES = ("mse", "weighted_chi2", "joint", "weighted_channels")

PRIMARY_MODEL_NAMES = ("flux_only", "loss_ivar", "input_ivar", "weighted_input", "joint_ivar")
MODEL_NAMES = (*PRIMARY_MODEL_NAMES, "weighted_output")


@dataclass(frozen=True)
class ModelConfig:
    """What one model sees, what it predicts and how its reconstruction is scored."""

    name: str
    model_id: str
    input_representation: str
    output_representation: str
    reconstruction_loss: str
    gamma_ivar: float | None = None

    def __post_init__(self) -> None:
        if self.input_representation not in INPUT_REPRESENTATIONS:
            raise ValueError(f"unknown input_representation {self.input_representation!r}")
        if self.output_representation not in OUTPUT_REPRESENTATIONS:
            raise ValueError(f"unknown output_representation {self.output_representation!r}")
        if self.reconstruction_loss not in RECONSTRUCTION_LOSSES:
            raise ValueError(f"unknown reconstruction_loss {self.reconstruction_loss!r}")
        required_output = {
            "mse": "flux",
            "weighted_chi2": "flux",
            "joint": "weighted_flux_ivar",
            "weighted_channels": "weighted_flux_norm_ivar",
        }[self.reconstruction_loss]
        if self.output_representation != required_output:
            raise ValueError(
                f"the {self.reconstruction_loss} loss requires {required_output} output"
            )
        if self.reconstruction_loss == "weighted_channels" and (
            self.input_representation != "weighted_flux_ivar"
        ):
            raise ValueError("the weighted_channels loss requires weighted_flux_ivar input")
        if self.reconstruction_loss == "weighted_channels" and (
            self.gamma_ivar is None or not np.isfinite(self.gamma_ivar) or self.gamma_ivar <= 0
        ):
            raise ValueError("the weighted_channels loss needs finite gamma_ivar > 0")
        if self.reconstruction_loss == "joint" and (self.gamma_ivar is None or self.gamma_ivar < 0):
            raise ValueError(f"the joint loss needs gamma_ivar >= 0, got {self.gamma_ivar}")
        if not self.predicts_ivar and self.gamma_ivar is not None:
            raise ValueError("gamma_ivar only applies to losses with IVAR reconstruction")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        return build_config(cls, load_yaml(path), str(path))

    @property
    def uses_ivar_input(self) -> bool:
        return self.input_representation != "flux"

    @property
    def predicts_ivar(self) -> bool:
        return self.output_representation != "flux"


@dataclass(frozen=True)
class ArchitectureConfig:
    hidden_dims: tuple[int, ...] = (128, 64, 32)
    activation: str = "silu"
    latent_dim: int = 4

    def __post_init__(self) -> None:
        if not self.hidden_dims or min(self.hidden_dims) < 1:
            raise ValueError(f"hidden_dims must be positive, got {self.hidden_dims}")
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}")


@dataclass(frozen=True)
class TrainingConfig:
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 100
    shuffle: bool = True
    drop_last: bool = True

    def __post_init__(self) -> None:
        if self.optimizer != "adam":
            raise ValueError(f"unsupported optimizer {self.optimizer!r}")
        if self.learning_rate <= 0 or self.batch_size < 1 or self.epochs < 0:
            raise ValueError("learning_rate, batch_size and epochs must be positive")


@dataclass(frozen=True)
class RegularizationConfig:
    """Latent regularization, shared by every model in a comparison.

    The KL term is summed over latent dimensions and averaged over the batch. The MMD
    uses ``k(x, y) = exp(-|x - y|^2 / (2 * mmd_bandwidth^2))``.
    """

    beta_kl: float = 1e-4
    lambda_mmd: float = 1e-3
    mmd_kernel: str = "rbf"
    mmd_bandwidth: float = 2.0
    mmd_estimator: str = "biased"

    def __post_init__(self) -> None:
        if self.beta_kl < 0 or self.lambda_mmd < 0:
            raise ValueError("beta_kl and lambda_mmd must be non-negative")
        if self.mmd_kernel != "rbf":
            raise ValueError(f"unsupported mmd_kernel {self.mmd_kernel!r}")
        if self.mmd_bandwidth <= 0:
            raise ValueError(f"mmd_bandwidth must be positive, got {self.mmd_bandwidth}")
        if self.mmd_estimator not in ("biased", "unbiased"):
            raise ValueError(f"unknown mmd_estimator {self.mmd_estimator!r}")

    def scaled(self, scale: float) -> RegularizationConfig:
        """Both coefficients multiplied by ``scale`` (the regularization pilot)."""
        return dataclasses.replace(
            self, beta_kl=self.beta_kl * scale, lambda_mmd=self.lambda_mmd * scale
        )


@dataclass(frozen=True)
class LoggingConfig:
    train_every_steps: int = 100
    validation_every_epochs: int = 1
    figures_every_epochs: int = 10
    checkpoint_every_epochs: int = 10


@dataclass(frozen=True)
class WandbConfig:
    project: str = "ivar-vae"
    entity: str | None = None
    mode: str = "online"

    def __post_init__(self) -> None:
        if self.mode not in ("online", "offline", "disabled"):
            raise ValueError(f"wandb mode must be online, offline or disabled, got {self.mode!r}")


@dataclass(frozen=True)
class BaseConfig:
    """Everything shared by the models of one comparison (``configs/base.yaml``)."""

    architecture: ArchitectureConfig = ArchitectureConfig()
    training: TrainingConfig = TrainingConfig()
    regularization: RegularizationConfig = RegularizationConfig()
    logging: LoggingConfig = LoggingConfig()
    wandb: WandbConfig = WandbConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> BaseConfig:
        return build_config(cls, load_yaml(path), str(path))


@dataclass(frozen=True)
class RunConfig:
    """The fully resolved configuration of one training run."""

    model: ModelConfig
    architecture: ArchitectureConfig
    training: TrainingConfig
    regularization: RegularizationConfig
    logging: LoggingConfig
    wandb: WandbConfig
    seed: int
    dataset: str
    output: str
    group: str
    benchmarks: str | None = None
    eval_config: str | None = None
    max_steps: int | None = None
    regularization_scale: float = 1.0

    @property
    def run_name(self) -> str:
        """Systematic W&B run name, e.g. ``D-weighted-input-z4-seed42``."""
        name = self.model.name.replace("_", "-")
        return f"{self.model.model_id}-{name}-z{self.architecture.latent_dim}-seed{self.seed}"

    @classmethod
    def from_dict(cls, raw: dict) -> RunConfig:
        return build_config(cls, raw, "run config")


def resolve_run_config(
    base: BaseConfig,
    model: ModelConfig,
    *,
    seed: int,
    dataset: str,
    output: str,
    group: str,
    benchmarks: str | None = None,
    eval_config: str | None = None,
    epochs: int | None = None,
    max_steps: int | None = None,
    regularization_scale: float = 1.0,
    beta_kl: float | None = None,
    lambda_mmd: float | None = None,
    gamma_ivar: float | None = None,
    wandb_mode: str | None = None,
) -> RunConfig:
    """Merge the shared configuration, one model and any command-line overrides."""
    training = base.training
    if epochs is not None:
        training = dataclasses.replace(training, epochs=epochs)
    regularization = base.regularization
    if beta_kl is not None:
        regularization = dataclasses.replace(regularization, beta_kl=beta_kl)
    if lambda_mmd is not None:
        regularization = dataclasses.replace(regularization, lambda_mmd=lambda_mmd)
    regularization = regularization.scaled(regularization_scale)
    if gamma_ivar is not None:
        if not model.predicts_ivar:
            raise ValueError(f"gamma_ivar does not apply to model {model.name!r}")
        model = dataclasses.replace(model, gamma_ivar=gamma_ivar)
    wandb = base.wandb if wandb_mode is None else dataclasses.replace(base.wandb, mode=wandb_mode)
    return RunConfig(
        model=model,
        architecture=base.architecture,
        training=training,
        regularization=regularization,
        logging=base.logging,
        wandb=wandb,
        seed=seed,
        dataset=str(dataset),
        output=str(output),
        group=group,
        benchmarks=None if benchmarks is None else str(benchmarks),
        eval_config=None if eval_config is None else str(eval_config),
        max_steps=max_steps,
        regularization_scale=regularization_scale,
    )


# --------------------------------------------------------------------------------------
# Evaluation configuration, shared by every model and by the analytical benchmarks
# --------------------------------------------------------------------------------------

# Independent random streams derived from the single evaluation seed.
EVALUATION_STREAMS = (
    "subset",  # which validation spectra form the fixed periodic-evaluation subset
    "oracle",  # exact-posterior draws of the analytical benchmark
    "posterior",  # latent posterior draws of a model
    "prior",  # latent prior draws of a model
    "sensitivity",  # which spectra form the sensitivity ensemble, and its latent draws
    "bootstrap",  # resampling for uncertainty estimates
)


@dataclass(frozen=True)
class PosteriorEvalConfig:
    mean_draws_training: int = 64
    mean_draws_final: int = 256
    population_draws_per_observation: int = 1
    population_sampling_repeats: int = 5
    credible_level: float = 0.90

    def __post_init__(self) -> None:
        if self.population_draws_per_observation != 1:
            raise ValueError("the population comparison uses one posterior draw per observation")
        if self.population_sampling_repeats > min(self.mean_draws_training, self.mean_draws_final):
            raise ValueError("population_sampling_repeats cannot exceed the number of draws")


@dataclass(frozen=True)
class PriorEvalConfig:
    n_samples: int = 10_000


@dataclass(frozen=True)
class SnrEvalConfig:
    """Effective-S/N bins. The defaults are the bins of the pre-training figures."""

    bin_range: tuple[float, float] = (1.0, 50.0)
    n_bins: int = 10
    low_snr_max: float = 3.0
    medium_snr_max: float = 10.0

    @property
    def bin_edges(self) -> tuple[float, ...]:
        return tuple(float(edge) for edge in np.geomspace(*self.bin_range, self.n_bins + 1))


@dataclass(frozen=True)
class LineWindows:
    """Wavelength windows over which each line's flux is integrated."""

    line_1: tuple[float, float] = (0.0, 0.5)
    line_2: tuple[float, float] = (0.5, 1.0)

    def as_tuple(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (self.line_1, self.line_2)


@dataclass(frozen=True)
class SensitivityEvalConfig:
    alpha_line_1: float = 0.8
    alpha_line_2: float = 0.2
    boundary: float = 0.5
    n_ratios: int = 41
    min_ratio: float = 0.04
    max_ratio: float = 25.0
    total_ivar: float = 26.0
    n_ensemble_spectra: int = 256
    ensemble_min_factor: float = 0.5
    ensemble_max_factor: float = 2.0
    n_ensemble_factors: int = 9
    absolute_scale_factors: tuple[float, ...] = (0.5, 1.0, 2.0)

    def __post_init__(self) -> None:
        if self.n_ratios % 2 == 0 or self.n_ensemble_factors % 2 == 0:
            raise ValueError("n_ratios and n_ensemble_factors must be odd, to include no change")
        if abs(self.min_ratio * self.max_ratio - 1.0) > 1e-9:
            raise ValueError("min_ratio and max_ratio must be reciprocal, to centre on 1:1")
        if abs(self.ensemble_min_factor * self.ensemble_max_factor - 1.0) > 1e-9:
            raise ValueError("the ensemble factors must be reciprocal, to centre on no change")
        if 1.0 not in self.absolute_scale_factors:
            raise ValueError("absolute_scale_factors must include 1.0, the unchanged IVAR")


@dataclass(frozen=True)
class BootstrapConfig:
    n_resamples: int = 1000


@dataclass(frozen=True)
class EvaluationConfig:
    seed: int = 12345
    validation_subset_size: int = 2000
    posterior: PosteriorEvalConfig = PosteriorEvalConfig()
    prior: PriorEvalConfig = PriorEvalConfig()
    snr: SnrEvalConfig = SnrEvalConfig()
    line_windows: LineWindows = LineWindows()
    example_snrs: tuple[float, ...] = (1.2, 2.5, 6.0, 25.0)
    sensitivity: SensitivityEvalConfig = SensitivityEvalConfig()
    bootstrap: BootstrapConfig = BootstrapConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvaluationConfig:
        return build_config(cls, load_yaml(path), str(path))

    def stream_seed(self, stream: str) -> tuple[int, int]:
        """``(seed, stream index)``: the entropy and spawn key of one random stream."""
        return self.seed, EVALUATION_STREAMS.index(stream)
