from __future__ import annotations

import os

# Tests run on the CPU so they never compete with training runs for the GPUs. This has
# to be set before JAX is first imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from ivar_vae.config import DataConfig  # noqa: E402
from ivar_vae.data import Dataset, SpectralModel, generate_split  # noqa: E402
from ivar_vae.runtime import configure_jax  # noqa: E402

configure_jax()

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "data"
REGIMES = ("clean", "constant_snr", "variable_snr", "regional_snr")
NOISY_REGIMES = REGIMES[1:]

# Large enough for tight statistical tolerances, small enough to keep the suite fast.
N_TEST_SAMPLES = 20_000


def load_config(name: str) -> DataConfig:
    return replace(DataConfig.from_yaml(CONFIG_DIR / f"{name}.yaml"), n_train=N_TEST_SAMPLES)


@pytest.fixture(scope="session")
def datasets() -> dict[str, Dataset]:
    return {name: generate_split(load_config(name), "train") for name in REGIMES}


@pytest.fixture(scope="session")
def model() -> SpectralModel:
    return SpectralModel.from_config(load_config("regional_snr"))


# --------------------------------------------------------------------------------------
# Small saved datasets, benchmarks and evaluation settings for the network tests
# --------------------------------------------------------------------------------------

TINY = {"n_pixels": 64, "n_train": 768, "n_val": 400, "n_test": 64}
TINY_EVALUATION = """
seed: 7
validation_subset_size: 96
posterior:
  mean_draws_training: 8
  mean_draws_final: 16
  population_sampling_repeats: 3
prior:
  n_samples: 256
sensitivity:
  n_ratios: 9
  n_ensemble_spectra: 24
  n_ensemble_factors: 5
bootstrap:
  n_resamples: 100
"""
MODEL_DIR = CONFIG_DIR.parent / "model"


class Tiny:
    """Paths of the small datasets written once per test session."""

    def __init__(self, root: Path):
        self.root = root
        self.eval_config = root / "evaluation.yaml"

    def data(self, name: str) -> Path:
        return self.root / "data" / name

    def benchmark(self, name: str) -> Path:
        return self.root / "benchmarks" / name / "val"


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> Tiny:
    from ivar_vae.benchmarks import build_benchmark, save_benchmark
    from ivar_vae.config import EvaluationConfig
    from ivar_vae.data import load_split, write_dataset_dir

    out = Tiny(tmp_path_factory.mktemp("tiny"))
    out.eval_config.write_text(TINY_EVALUATION)
    eval_config = EvaluationConfig.from_yaml(out.eval_config)
    for name in ("regional_snr", "constant_snr", "clean"):
        config = replace(DataConfig.from_yaml(CONFIG_DIR / f"{name}.yaml"), **TINY)
        write_dataset_dir(config, out.data(name))
        if name != "clean":
            benchmark = build_benchmark(
                load_split(out.data(name), "val"), config, eval_config, "val"
            )
            save_benchmark(benchmark, out.benchmark(name))
    return out


def model_config(name: str):
    from ivar_vae.config import ModelConfig

    return ModelConfig.from_yaml(MODEL_DIR / f"{name}.yaml")
