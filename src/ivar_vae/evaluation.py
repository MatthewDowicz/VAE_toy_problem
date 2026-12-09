"""Model inference and the three scientific tests.

Every model is evaluated the same way, from the same saved observations, with the same
random draws:

1. **Reconstruction accuracy.** How close is the model's point estimate of each
   intrinsic spectrum to the truth, and to the Bayesian posterior mean?
2. **Population recovery.** Do decoded posterior samples (and decoded prior samples)
   reproduce the distribution of intrinsic spectra?
3. **IVAR utilization.** With the flux held fixed, does the inferred spectrum respond to
   a change of IVAR the way the exact posterior does?

Four ways of using a trained model appear below:

- ``decoder_at_mean``: ``D(mu(x))``, the conventional deterministic reconstruction;
- ``posterior_mean``: ``E_q[D(z)]``, the average of decoded posterior draws, which is the
  point estimate to compare with the Bayesian posterior mean;
- posterior samples: ``D(z)`` for one ``z ~ q(z | x)`` per spectrum, the quantity to
  compare with exact posterior samples;
- prior samples: ``D(z)`` for ``z ~ N(0, I)``, spectra generated without an observation.

Inference runs in single precision on the accelerator; every metric is computed from
its outputs in double precision by :mod:`ivar_vae.metrics`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ivar_vae import analytical, metrics
from ivar_vae.benchmarks import Benchmark, reference_metrics
from ivar_vae.config import DataConfig, EvaluationConfig
from ivar_vae.data import Dataset, SpectralModel
from ivar_vae.models import InfoVAE
from ivar_vae.representations import FLUX_RECOVERY_IVAR_FLOOR, prepare_input
from ivar_vae.types import Normalization

# --------------------------------------------------------------------------------------
# Compiled inference
# --------------------------------------------------------------------------------------


class SpectralConstants(NamedTuple):
    """The known spectral family, on the device, for measuring decoded spectra."""

    baseline: jax.Array
    direction: jax.Array
    direction_norm2: jax.Array
    window_masks: jax.Array
    pixel_width: jax.Array
    total_line_flux: jax.Array
    continuum: jax.Array


def spectral_constants(spectral: SpectralModel, windows=None) -> SpectralConstants:
    return SpectralConstants(
        baseline=jnp.asarray(spectral.baseline, jnp.float32),
        direction=jnp.asarray(spectral.direction, jnp.float32),
        direction_norm2=jnp.asarray(np.sum(spectral.direction**2), jnp.float32),
        window_masks=jnp.asarray(spectral.window_masks(windows=windows), jnp.float32),
        pixel_width=jnp.asarray(spectral.pixel_width, jnp.float32),
        total_line_flux=jnp.asarray(spectral.total_line_flux, jnp.float32),
        continuum=jnp.asarray(spectral.continuum, jnp.float32),
    )


def project_alpha(flux, c: SpectralConstants):
    """Device version of :func:`ivar_vae.metrics.project_alpha`."""
    return jnp.sum((flux - c.baseline) * c.direction, axis=-1) / c.direction_norm2


def manifold_rmse(flux, alpha, c: SpectralConstants):
    """Device version of :func:`ivar_vae.metrics.manifold_rmse`, given the projection."""
    residual = flux - c.baseline - alpha[..., None] * c.direction
    return jnp.sqrt(jnp.mean(residual**2, axis=-1))


def line_fractions(flux, c: SpectralConstants):
    """Device version of :func:`ivar_vae.metrics.line_flux_fractions`."""
    return ((flux - c.continuum) * c.pixel_width) @ c.window_masks.T / c.total_line_flux


def _encode(model: InfoVAE, flux_obs, ivar, mean_train_ivar: float):
    x = prepare_input(flux_obs, ivar, model.input_representation, mean_train_ivar, model.continuum)
    return jax.vmap(model.encode)(x)


def _recovery_stats(prediction, continuum, axis):
    """Reduce Model F's draw-level diagnostics over pixels and, if present, draws."""
    finite = jnp.isfinite(prediction.flux)
    return {
        "recovery_min_norm_ivar": jnp.min(prediction.norm_ivar, axis=axis),
        "recovery_floor_fraction": jnp.mean(
            prediction.norm_ivar < FLUX_RECOVERY_IVAR_FLOOR, axis=axis
        ),
        "recovery_nonfinite_flux_fraction": jnp.mean(~finite, axis=axis),
        "recovery_max_abs_centered_flux": jnp.max(
            jnp.where(finite, jnp.abs(prediction.flux - continuum), 0.0), axis=axis
        ),
    }


@eqx.filter_jit
def posterior_inference(
    model: InfoVAE, flux_obs, ivar, eps, c: SpectralConstants, mean_train_ivar: float, n_keep: int
):
    """Encode a batch and decode ``K`` posterior draws of every spectrum.

    ``flux_obs`` and ``ivar`` have shape ``(n, n_pixels)`` and ``eps`` is standard normal
    noise of shape ``(n, K, latent_dim)``. The full spectra of the first ``n_keep`` draws
    are summarized individually; all K are averaged into the posterior-mean spectrum.
    """
    mean, logvar = _encode(model, flux_obs, ivar, mean_train_ivar)
    latents = mean[:, None, :] + jnp.exp(0.5 * logvar)[:, None, :] * eps
    at_mean = jax.vmap(model.decode)(mean)
    draws = jax.vmap(jax.vmap(model.decode))(latents)
    alpha_draws = project_alpha(draws.flux, c)
    kept = draws.flux[:, :n_keep]
    out = {
        "latent_mean": mean,
        "latent_logvar": logvar,
        "flux_decoder_at_mean": at_mean.flux,
        "flux_posterior_mean": jnp.mean(draws.flux, axis=1),
        "alpha_draws": alpha_draws,
        "sample_manifold_rmse": manifold_rmse(kept, alpha_draws[:, :n_keep], c),
        "sample_line_fractions": line_fractions(kept, c),
    }
    if at_mean.log_norm_ivar is not None:
        out["log_norm_ivar_at_mean"] = at_mean.log_norm_ivar
    if at_mean.norm_ivar is not None:
        out["norm_ivar_at_mean"] = at_mean.norm_ivar
        out.update(_recovery_stats(draws, c.continuum, axis=(1, 2)))
    return out


@eqx.filter_jit
def prior_inference(model: InfoVAE, latents, c: SpectralConstants):
    """Decode latents drawn from the prior and measure the spectra they produce."""
    prediction = jax.vmap(model.decode)(latents)
    flux = prediction.flux
    alpha = project_alpha(flux, c)
    out = {
        "alpha": alpha,
        "manifold_rmse": manifold_rmse(flux, alpha, c),
        "line_fractions": line_fractions(flux, c),
    }
    if prediction.norm_ivar is not None:
        out.update(_recovery_stats(prediction, c.continuum, axis=-1))
    return out


# --------------------------------------------------------------------------------------
# The evaluation of one model on one set of spectra
# --------------------------------------------------------------------------------------


@dataclass
class EvaluationResult:
    """Scalar metrics, per-bin details and per-observation predictions of one evaluation."""

    metrics: dict[str, float]
    oracle: dict[str, float]
    details: dict
    predictions: dict[str, np.ndarray]
    prior: dict[str, np.ndarray]
    sensitivity: dict[str, np.ndarray] = field(default_factory=dict)

    def flat(self, prefix: str) -> dict[str, float]:
        """Metrics under ``<prefix>/...`` and the oracle references under ``oracle/...``."""
        logged = {f"{prefix}/{key}": value for key, value in self.metrics.items()}
        logged.update({f"oracle/{key}": value for key, value in self.oracle.items()})
        return logged


def _to_numpy(tree: dict) -> dict[str, np.ndarray]:
    return {key: np.asarray(value) for key, value in tree.items()}


def _concatenate(chunks: list[dict]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def fallback_examples(alpha: np.ndarray, n: int, alpha_range=(0.0, 1.0)) -> np.ndarray:
    """Example spectra spread evenly in alpha, for data without a range of S/N."""
    lo, hi = alpha_range
    targets = lo + (hi - lo) * (np.arange(n) + 0.5) / n
    return np.array([int(np.argmin(np.abs(alpha - target))) for target in targets])


# Reference values of the oracle that are logged next to every model's metrics.
_ORACLE_KEYS = (
    "mle_alpha_rmse",
    "cmle_alpha_rmse",
    "bayes_alpha_rmse",
    "bayes_flux_rmse",
    "bayes_alpha_rmse_low_snr",
    "bayes_alpha_rmse_medium_snr",
    "bayes_alpha_rmse_high_snr",
    "posterior_alpha_w1",
    "posterior_dispersion_ratio",
    "posterior_low_snr_alpha_w1",
    "posterior_low_snr_dispersion_ratio",
    "posterior_mean_alpha_w1",
    "posterior_mean_dispersion_ratio",
    "posterior_mean_low_snr_dispersion_ratio",
    "truth_alpha_w1",
    "truth_dispersion_ratio",
)


class Evaluator:
    """Runs the three tests on a fixed set of spectra with fixed random draws.

    One evaluator is built per (split, selection of spectra, number of draws) and then
    called with a model as often as needed. Everything except the model is fixed at
    construction, so two models, or two checkpoints of one model, are compared on
    identical observations and identical latent noise.
    """

    def __init__(
        self,
        dataset: Dataset,
        data_config: DataConfig,
        normalization: Normalization,
        eval_config: EvaluationConfig,
        benchmark: Benchmark | None = None,
        *,
        indices: np.ndarray | None = None,
        n_draws: int,
        chunk_size: int = 250,
    ):
        self.eval_config = eval_config
        self.normalization = normalization
        self.alpha_range = data_config.alpha_range
        self.spectral = SpectralModel.from_config(data_config)
        self.windows = eval_config.line_windows.as_tuple()
        self.constants = spectral_constants(self.spectral, self.windows)
        self.n_draws = int(n_draws)
        self.n_repeats = eval_config.posterior.population_sampling_repeats
        self.chunk_size = int(chunk_size)
        self.benchmark = benchmark

        self.indices = np.arange(len(dataset)) if indices is None else np.asarray(indices)
        selected = dataset.take(self.indices)
        self.noisy = not dataset.is_noiseless
        self.flux_obs = np.asarray(selected.flux_obs, np.float32)
        self.ivar = np.asarray(selected.finite_ivar(), np.float32)
        self.ivar_true = selected.finite_ivar()
        self.flux_true = selected.flux_true
        self.alpha_true = selected.alpha
        self.sample_id = selected.sample_id
        self.snr = selected.snr
        self.snr_eff = (
            analytical.effective_snr(selected.ivar, self.spectral)
            if self.noisy
            else np.full(len(selected), np.inf)
        )

        self.oracle = None
        self.reference: dict = {}
        if benchmark is not None:
            if not np.array_equal(benchmark.oracle["sample_id"][self.indices], self.sample_id):
                raise ValueError("the benchmark does not belong to these spectra")
            self.oracle = {
                "alpha_mle": benchmark.oracle["alpha_mle"][self.indices],
                "alpha_cmle": benchmark.oracle["alpha_cmle"][self.indices],
                "alpha_bayes": benchmark.oracle["alpha_posterior_mean"][self.indices],
                "sigma_post": np.sqrt(benchmark.oracle["alpha_posterior_variance"][self.indices]),
                "alpha_samples": benchmark.oracle["alpha_posterior_samples"][:, self.indices],
            }
            self.reference = reference_metrics(
                benchmark.oracle, self.spectral, eval_config, self.alpha_range, self.indices
            )
            example_indices = benchmark.example_indices
        else:
            example_indices = fallback_examples(
                dataset.alpha, len(eval_config.example_snrs), self.alpha_range
            )
        examples = dataset.take(example_indices)
        self.examples = {
            "wavelength": self.spectral.wavelength,
            "example_indices": np.asarray(example_indices),
            "example_flux_obs": examples.flux_obs,
            "example_flux_true": examples.flux_true,
            "example_alpha_true": examples.alpha,
            "example_snr": examples.snr,
            "example_effective_snr": (
                analytical.effective_snr(examples.ivar, self.spectral)
                if self.noisy
                else np.full(len(examples), np.inf)
            ),
        }
        self._example_inputs = (
            np.asarray(examples.flux_obs, np.float32),
            np.asarray(examples.finite_ivar(), np.float32),
        )
        if benchmark is not None:
            bayes = benchmark.oracle["alpha_posterior_mean"][example_indices]
            self.examples["example_alpha_bayes"] = bayes
            self.examples["example_flux_bayes"] = self.spectral.flux(bayes)

    # ---------------------------------------------------------------- inference

    def _noise(self, stream: str, index: int, shape: tuple[int, ...]) -> np.ndarray:
        """Standard-normal noise from one fixed evaluation stream.

        Drawn with NumPy from the evaluation seed, so it depends on nothing but the seed
        and the shape: every model with the same latent dimension gets the same draws.
        """
        seed, stream_index = self.eval_config.stream_seed(stream)
        entropy = np.random.SeedSequence(entropy=seed, spawn_key=(stream_index, index))
        return np.random.default_rng(entropy).standard_normal(shape, dtype=np.float32)

    def _infer(self, model: InfoVAE, flux, ivar, eps) -> dict[str, np.ndarray]:
        """Posterior inference in chunks of one fixed size, so it is compiled only once.

        The last chunk is filled up by repeating rows, and the repeats are discarded.
        """
        n = flux.shape[0]
        chunks = []
        for start in range(0, n, self.chunk_size):
            rows = np.arange(start, min(start + self.chunk_size, n))
            padded = np.resize(rows, self.chunk_size)
            out = posterior_inference(
                model,
                flux[padded],
                ivar[padded],
                eps[padded],
                self.constants,
                self.normalization.mean_train_ivar,
                self.n_repeats,
            )
            chunks.append({key: np.asarray(value)[: rows.size] for key, value in out.items()})
        return _concatenate(chunks)

    def _latent_noise(self, stream: str, index: int, n: int, model: InfoVAE) -> np.ndarray:
        return self._noise(stream, index, (n, self.n_draws, model.latent_dim))

    def _posterior(self, model: InfoVAE) -> dict[str, np.ndarray]:
        eps = self._latent_noise("posterior", 0, len(self.indices), model)
        return self._infer(model, self.flux_obs, self.ivar, eps)

    def _examples(self, model: InfoVAE) -> dict[str, np.ndarray]:
        flux, ivar = self._example_inputs
        out = self._infer(model, flux, ivar, self._latent_noise("posterior", 1, len(flux), model))
        posterior_mean = out["flux_posterior_mean"].astype(float)
        at_mean = out["flux_decoder_at_mean"].astype(float)
        examples = {
            **self.examples,
            "example_flux_posterior_mean": posterior_mean,
            "example_flux_decoder_at_mean": at_mean,
            "example_alpha_posterior_mean": metrics.project_alpha(posterior_mean, self.spectral),
            "example_alpha_decoder_at_mean": metrics.project_alpha(at_mean, self.spectral),
            "example_flux_rmse_posterior_mean": metrics.flux_rmse_per_spectrum(
                posterior_mean, self.examples["example_flux_true"]
            ),
        }
        if "norm_ivar_at_mean" in out:
            norm_ivar = np.exp(out["log_norm_ivar_at_mean"].astype(float))
            examples["example_ivar_obs"] = ivar
            examples["example_ivar_decoder_at_mean"] = (
                self.normalization.mean_train_ivar * norm_ivar
            )
        return examples

    def _prior(self, model: InfoVAE, chunk: int = 2000) -> dict[str, np.ndarray]:
        n = self.eval_config.prior.n_samples
        latents = self._noise("prior", 0, (n, model.latent_dim))
        chunks = []
        for start in range(0, n, chunk):
            rows = np.arange(start, min(start + chunk, n))
            out = prior_inference(model, latents[np.resize(rows, chunk)], self.constants)
            chunks.append({key: np.asarray(value)[: rows.size] for key, value in out.items()})
        return {f"prior_{key}": value for key, value in _concatenate(chunks).items()}

    def _sensitivity_alpha(self, model: InfoVAE, flux, ivar, eps):
        """Mean and std of posterior alpha for spectra ``(m, P)`` under IVAR ``(m, S, P)``.

        ``eps`` is ``(m, K, latent_dim)``: the same latent noise is used for every one of
        the S IVAR profiles of a spectrum, so differences between them reflect the
        encoder's response to IVAR and not sampling noise.
        """
        m, n_settings = ivar.shape[:2]
        out = self._infer(
            model,
            np.repeat(np.asarray(flux, np.float32), n_settings, axis=0),
            np.asarray(ivar, np.float32).reshape(m * n_settings, -1),
            np.repeat(eps, n_settings, axis=0),
        )
        alpha = out["alpha_draws"].astype(float).reshape(m, n_settings, -1)
        return alpha.mean(axis=-1), alpha.std(axis=-1, ddof=1)

    # ------------------------------------------------------------------ metrics

    def __call__(self, model: InfoVAE) -> EvaluationResult:
        out = self._posterior(model)
        spectral, alpha_range, truth = self.spectral, self.alpha_range, self.alpha_true
        values: dict[str, float] = {}
        details: dict = {
            "n_spectra": int(truth.size),
            "n_draws": self.n_draws,
            "alpha_range": list(alpha_range),
            "low_snr_max": self.eval_config.snr.low_snr_max,
            "medium_snr_max": self.eval_config.snr.medium_snr_max,
        }
        if self.benchmark is not None:
            details["sensitivity_inputs"] = self.benchmark.metadata["sensitivity"]

        # ---- Test 1: reconstruction of individual spectra -------------------------
        estimates = {}
        per_spectrum = {}
        for name in ("decoder_at_mean", "posterior_mean"):
            flux = out[f"flux_{name}"].astype(float)
            alpha = metrics.project_alpha(flux, spectral)
            estimates[name] = alpha
            per_spectrum[name] = {
                "flux_rmse": metrics.flux_rmse_per_spectrum(flux, self.flux_true),
                "manifold_rmse": metrics.manifold_rmse(flux, spectral),
                "line_fractions": metrics.line_flux_fractions(flux, spectral, self.windows),
            }
            prefix = f"reconstruction/{name}"
            values[f"{prefix}/flux_rmse"] = metrics.rmse(flux - self.flux_true)
            values[f"{prefix}/alpha_rmse"] = metrics.rmse(alpha - truth)
            values[f"{prefix}/alpha_bias"] = float(np.mean(alpha - truth))
            values[f"{prefix}/manifold_rmse"] = metrics.rmse(per_spectrum[name]["manifold_rmse"])
            if name == "posterior_mean":
                masks = spectral.window_masks(windows=self.windows).astype(bool)
                for k, mask in enumerate(masks, start=1):
                    values[f"{prefix}/flux_rmse_line_{k}"] = metrics.rmse(
                        (flux - self.flux_true)[:, mask]
                    )
            if self.oracle is not None:
                bayes = self.oracle["alpha_bayes"]
                values[f"{prefix}/excess_alpha_mse"] = metrics.excess_mse(alpha, bayes, truth)
                values[f"{prefix}/oracle_gap_mse"] = metrics.oracle_gap_mse(alpha, bayes)

        alpha_hat = estimates["posterior_mean"]
        category = None
        if self.noisy:
            category = metrics.snr_category(
                self.snr_eff, self.eval_config.snr.low_snr_max, self.eval_config.snr.medium_snr_max
            )
            for index, label in enumerate(metrics.SNR_CATEGORIES):
                select = category == index
                if select.any():
                    values[f"reconstruction/alpha_rmse_{label}_snr"] = metrics.rmse(
                        (alpha_hat - truth)[select]
                    )
                    if self.oracle is not None:
                        values[f"reconstruction/oracle_gap_mse_{label}_snr"] = (
                            metrics.oracle_gap_mse(
                                alpha_hat[select], self.oracle["alpha_bayes"][select]
                            )
                        )
            details["by_snr_bin"] = self._by_snr_bin(estimates, per_spectrum)
        details["bias_by_alpha"] = self._bias_by_alpha(estimates)

        # ---- Test 2: populations ---------------------------------------------------
        draws = out["alpha_draws"].astype(float)
        samples = draws[:, : self.n_repeats].T  # (repeats, N): one draw per spectrum each
        sample_manifold = out["sample_manifold_rmse"].astype(float).T
        sample_lines = np.moveaxis(out["sample_line_fractions"].astype(float), 1, 0)
        low = category == 0 if category is not None else None

        def population(prefix: str, alpha: np.ndarray, manifold=None, lines=None) -> None:
            """``alpha`` is ``(N,)`` or ``(repeats, N)``; repeats are averaged."""
            alpha = np.atleast_2d(alpha)
            ratios = [metrics.dispersion_ratio(a, alpha_range) for a in alpha]
            values[f"{prefix}/alpha_w1"] = float(
                np.mean([metrics.alpha_w1(a, alpha_range) for a in alpha])
            )
            values[f"{prefix}/dispersion_ratio"] = float(np.mean(ratios))
            values[f"{prefix}/out_of_range_fraction"] = metrics.out_of_range_fraction(
                alpha, alpha_range
            )
            if len(ratios) > 1:
                values[f"{prefix}/dispersion_ratio_seed_std"] = float(np.std(ratios))
            if manifold is not None:
                values[f"{prefix}/manifold_rmse"] = metrics.rmse(manifold)
            if lines is not None:
                values[f"{prefix}/line_flux_sum_rmse"] = metrics.line_flux_sum_rmse(lines)

        population("population/posterior", samples, sample_manifold, sample_lines)
        population(
            "population/posterior_mean",
            alpha_hat,
            per_spectrum["posterior_mean"]["manifold_rmse"],
            per_spectrum["posterior_mean"]["line_fractions"],
        )
        population("population/decoder_at_mean", estimates["decoder_at_mean"])
        if low is not None and low.sum() > 1:
            population("population/posterior_low_snr", samples[:, low])
            population("population/posterior_mean_low_snr", alpha_hat[low])

        prior = self._prior(model)
        population(
            "population/prior",
            prior["prior_alpha"].astype(float),
            prior["prior_manifold_rmse"].astype(float),
            prior["prior_line_fractions"].astype(float),
        )

        # ---- Posterior uncertainty of individual spectra ---------------------------
        posterior_std = np.std(draws, axis=1, ddof=1)
        level = self.eval_config.posterior.credible_level
        coverage = metrics.interval_coverage(draws, truth, level)
        percent = round(100 * level)
        values[f"calibration/coverage_{percent}"] = coverage["coverage"]
        values[f"calibration/coverage_{percent}_expected"] = coverage["expected"]
        values["calibration/posterior_std_mean"] = float(np.mean(posterior_std))
        if low is not None and low.sum() > 1:
            values[f"calibration/coverage_{percent}_low_snr"] = metrics.interval_coverage(
                draws[low], truth[low], level
            )["coverage"]
        if self.oracle is not None:
            ratio = posterior_std / self.oracle["sigma_post"]
            values["calibration/posterior_std_ratio"] = float(np.median(ratio))
            if low is not None and low.sum() > 1:
                values["calibration/posterior_std_ratio_low_snr"] = float(np.median(ratio[low]))

        # ---- Latent diagnostics ---------------------------------------------------
        latent_mean = out["latent_mean"].astype(float)
        latent_logvar = out["latent_logvar"].astype(float)
        latent_std = np.exp(0.5 * latent_logvar)
        values["latent/mean_abs"] = float(np.mean(np.abs(latent_mean)))
        values["latent/posterior_std_mean"] = float(np.mean(latent_std))
        values["latent/posterior_std_min"] = float(np.min(latent_std))
        values["latent/posterior_std_max"] = float(np.max(latent_std))
        kl = 0.5 * (latent_mean**2 + np.exp(latent_logvar) - 1.0 - latent_logvar)
        for k, value in enumerate(kl.mean(axis=0)):
            values[f"latent/kl_per_dimension_{k}"] = float(value)

        # ---- Models E and F: reconstruction of the IVAR itself -----------------------
        if "log_norm_ivar_at_mean" in out:
            target = self.ivar_true / self.normalization.mean_train_ivar
            log_prediction = out["log_norm_ivar_at_mean"].astype(float)
            log_error = log_prediction - np.log(target)
            values["joint/ivar_log_rmse"] = metrics.rmse(log_error)
            values["joint/ivar_relative_error"] = float(np.mean(np.abs(np.expm1(log_error))))
            if "norm_ivar_at_mean" in out:
                values["joint/normalized_ivar_rmse"] = metrics.rmse(np.exp(log_prediction) - target)
                details["flux_recovery"] = self._flux_recovery(out, prior, values)

        # ---- Test 3: response to IVAR ------------------------------------------------
        sensitivity = {}
        if self.benchmark is not None:
            sensitivity = self._sensitivity(model, values)

        predictions = {
            "sample_id": self.sample_id,
            "alpha_true": truth,
            "effective_snr": self.snr_eff,
            "snr": self.snr,
            "alpha_decoder_at_mean": estimates["decoder_at_mean"],
            "alpha_posterior_mean": alpha_hat,
            "alpha_posterior_std": posterior_std,
            "alpha_posterior_samples": samples,
            "posterior_rank": np.mean(draws < truth[:, None], axis=1),
            "flux_rmse_decoder_at_mean": per_spectrum["decoder_at_mean"]["flux_rmse"],
            "flux_rmse_posterior_mean": per_spectrum["posterior_mean"]["flux_rmse"],
            "manifold_rmse_decoder_at_mean": per_spectrum["decoder_at_mean"]["manifold_rmse"],
            "manifold_rmse_posterior_mean": per_spectrum["posterior_mean"]["manifold_rmse"],
            "line_fractions_posterior_mean": per_spectrum["posterior_mean"]["line_fractions"],
            "line_fractions_true": metrics.line_flux_fractions(
                self.flux_true, spectral, self.windows
            ),
            "sample_manifold_rmse": sample_manifold,
            "sample_line_fractions": sample_lines,
            "latent_mean": out["latent_mean"],
            "latent_logvar": out["latent_logvar"],
            **self._examples(model),
        }
        if self.oracle is not None:
            predictions.update(
                alpha_mle=self.oracle["alpha_mle"],
                alpha_cmle=self.oracle["alpha_cmle"],
                alpha_bayes=self.oracle["alpha_bayes"],
                sigma_post_exact=self.oracle["sigma_post"],
                alpha_exact_posterior_samples=self.oracle["alpha_samples"],
            )
        reference = {key: self.reference[key] for key in _ORACLE_KEYS if key in self.reference}
        return EvaluationResult(values, reference, details, predictions, prior, sensitivity)

    def _flux_recovery(self, posterior: dict, prior: dict, values: dict) -> dict:
        """Track inverse-IVAR amplification at the latent mean and over decoded draws."""
        w = posterior["norm_ivar_at_mean"].astype(float)
        flux = posterior["flux_decoder_at_mean"].astype(float)
        floor = FLUX_RECOVERY_IVAR_FLOOR
        finite = np.isfinite(flux)
        values.update(
            {
                "recovery/decoder_at_mean/min_norm_ivar": float(w.min()),
                "recovery/decoder_at_mean/floor_fraction": float(np.mean(w < floor)),
                "recovery/decoder_at_mean/nonfinite_flux_fraction": float(np.mean(~finite)),
                "recovery/decoder_at_mean/max_abs_centered_flux": float(
                    np.max(np.abs(flux[finite] - self.normalization.continuum), initial=0.0)
                ),
            }
        )
        for label, source, prefix in (("posterior", posterior, ""), ("prior", prior, "prior_")):
            for name, reduction in (
                ("min_norm_ivar", np.min),
                ("floor_fraction", np.mean),
                ("nonfinite_flux_fraction", np.mean),
                ("max_abs_centered_flux", np.max),
            ):
                values[f"recovery/{label}/{name}"] = float(
                    reduction(source[f"{prefix}recovery_{name}"])
                )

        # Fixed bins expose the behavior near the floor and allow comparison across seeds.
        lower = np.array([0.0, floor, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
        index = np.searchsorted(lower[1:], w, side="right")
        error = np.abs(flux - self.flux_true)
        counts, rmse, error_p99 = [], [], []
        for k in range(len(lower)):
            select = (index == k) & np.isfinite(w)
            residual = error[select & finite]
            counts.append(int(np.sum(select)))
            rmse.append(metrics.rmse(residual) if residual.size else None)
            error_p99.append(float(np.quantile(residual, 0.99)) if residual.size else None)
        return {
            "normalized_ivar_floor": floor,
            "predicted_norm_ivar_bin_lower": lower.tolist(),
            "pixel_count": counts,
            "intrinsic_flux_rmse": rmse,
            "abs_flux_error_p99": error_p99,
        }

    def _by_snr_bin(self, estimates: dict, per_spectrum: dict) -> dict:
        """Per-bin reconstruction metrics on the fixed effective-S/N bins."""
        edges = np.asarray(self.eval_config.snr.bin_edges)
        snr, truth = self.snr_eff, self.alpha_true
        index = metrics.assign_snr_bins(snr, edges)
        table = {
            "edges": edges.tolist(),
            "n_spectra": np.bincount(index, minlength=len(edges) - 1).tolist(),
        }

        def per_bin(values, func=np.mean):
            return metrics.binned_statistic(values, snr, edges, func).tolist()

        for name, alpha in estimates.items():
            table[f"{name}_alpha_rmse"] = metrics.binned_rmse(alpha - truth, snr, edges).tolist()
            table[f"{name}_alpha_bias"] = per_bin(alpha - truth)
            table[f"{name}_flux_rmse"] = per_bin(
                per_spectrum[name]["flux_rmse"] ** 2, lambda v: np.sqrt(np.mean(v))
            )
            table[f"{name}_manifold_rmse"] = per_bin(
                per_spectrum[name]["manifold_rmse"] ** 2, lambda v: np.sqrt(np.mean(v))
            )
            if self.oracle is not None:
                bayes = self.oracle["alpha_bayes"]
                table[f"{name}_oracle_gap_mse"] = per_bin((alpha - bayes) ** 2)
                table[f"{name}_excess_alpha_mse"] = per_bin(
                    (alpha - truth) ** 2 - (bayes - truth) ** 2
                )
        if self.oracle is not None:
            for name in ("mle", "cmle", "bayes"):
                table[f"oracle_{name}_alpha_rmse"] = metrics.binned_rmse(
                    self.oracle[f"alpha_{name}"] - truth, snr, edges
                ).tolist()
            # The spectral family is affine in alpha, so this is the exact oracle flux RMSE.
            table["oracle_bayes_flux_rmse"] = (
                np.asarray(table["oracle_bayes_alpha_rmse"]) * metrics.rmse(self.spectral.direction)
            ).tolist()
        return table

    def _bias_by_alpha(self, estimates: dict, n_bins: int = 10) -> dict:
        """Mean error in bins of the true alpha: compression of the range shows up here."""
        lo, hi = self.alpha_range
        edges = np.linspace(lo, hi, n_bins + 1)
        index = np.clip(np.digitize(self.alpha_true, edges) - 1, 0, n_bins - 1)
        table = {"edges": edges.tolist()}
        sources = dict(estimates)
        if self.oracle is not None:
            sources["oracle_bayes"] = self.oracle["alpha_bayes"]
        for name, alpha in sources.items():
            error = alpha - self.alpha_true
            table[name] = [
                float(error[index == k].mean()) if np.any(index == k) else float("nan")
                for k in range(n_bins)
            ]
        return table

    def _sensitivity(self, model: InfoVAE, values: dict) -> dict[str, np.ndarray]:
        """The three IVAR interventions of the benchmark, compared with the exact posterior."""
        bench = self.benchmark.sensitivity

        smooth_alpha, smooth_std = self._sensitivity_alpha(
            model,
            bench["smooth_flux"][None, :],
            bench["smooth_ivar"][None, :, :],
            self._latent_noise("sensitivity", 0, 1, model),
        )
        smooth = metrics.sensitivity_metrics(smooth_alpha[0], bench["smooth_alpha_bayes"])
        values["sensitivity/alpha_rmse_vs_oracle"] = smooth["alpha_rmse"]
        values["sensitivity/response_rmse_vs_oracle"] = smooth["response_rmse"]
        values["sensitivity/response_amplitude"] = smooth["response_amplitude"]
        values["sensitivity/oracle_response_amplitude"] = smooth["oracle_amplitude"]
        values["sensitivity/response_gain"] = smooth["response_gain"]

        # The ensemble spectra keep one set of latent noise across both interventions.
        ensemble_eps = self._latent_noise("sensitivity", 1, len(bench["ensemble_flux"]), model)
        ensemble_alpha, _ = self._sensitivity_alpha(
            model, bench["ensemble_flux"], bench["ensemble_ivar"], ensemble_eps
        )
        ensemble = metrics.sensitivity_metrics(ensemble_alpha, bench["ensemble_alpha_bayes"])
        values["sensitivity/ensemble/alpha_rmse_vs_oracle"] = ensemble["alpha_rmse"]
        values["sensitivity/ensemble/response_rmse_vs_oracle"] = ensemble["response_rmse"]
        values["sensitivity/ensemble/response_gain"] = ensemble["response_gain"]

        absolute_alpha, absolute_std = self._sensitivity_alpha(
            model, bench["ensemble_flux"], bench["absolute_ivar"], ensemble_eps
        )
        scales = bench["absolute_scales"]
        first, last = int(np.argmin(scales)), int(np.argmax(scales))
        span = np.log(scales[last] / scales[first])
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.log(absolute_std[:, last] / absolute_std[:, first]) / span
        exact = bench["absolute_sigma_post"]
        values["sensitivity/absolute/log_std_slope"] = float(np.nanmedian(slope))
        values["sensitivity/absolute/oracle_log_std_slope"] = float(
            np.median(np.log(exact[:, last] / exact[:, first]) / span)
        )

        return {
            "smooth_ratios": bench["smooth_ratios"],
            "smooth_alpha_vae": smooth_alpha[0],
            "smooth_alpha_std_vae": smooth_std[0],
            "smooth_alpha_oracle": bench["smooth_alpha_bayes"],
            "smooth_alpha_mle": bench["smooth_alpha_mle"],
            "ensemble_sample_id": bench["ensemble_sample_id"],
            "ensemble_factors": bench["ensemble_factors"],
            "ensemble_alpha_vae": ensemble_alpha,
            "ensemble_alpha_oracle": bench["ensemble_alpha_bayes"],
            "absolute_scales": scales,
            "absolute_alpha_vae": absolute_alpha,
            "absolute_alpha_std_vae": absolute_std,
            "absolute_alpha_oracle": bench["absolute_alpha_bayes"],
            "absolute_sigma_post_oracle": exact,
        }
