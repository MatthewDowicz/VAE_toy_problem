"""Compiled training steps and the training loop.

The step is a pure function, compiled once: nothing inside it logs, plots, touches a
file or leaves the accelerator. A whole epoch runs as one compiled scan over the step,
so the Python loop only sees epoch boundaries, where validation, logging and
checkpointing happen.

Random numbers come from independent streams derived from one training seed:

- ``model``: network initialization;
- ``shuffle``: the order of minibatches, one permutation per epoch;
- ``latent``: the latent noise and the MMD prior samples of each step.

Each key is a function of ``(seed, stream, epoch or step)``, so nothing random is
carried from step to step. Runs with the same seed therefore share initialization
(when their shapes agree), minibatch order and latent noise across models, and a run
resumed from a checkpoint continues exactly as if it had never stopped.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import yaml

from ivar_vae import checkpointing, tracking
from ivar_vae.benchmarks import load_benchmark
from ivar_vae.config import (
    EvaluationConfig,
    ModelConfig,
    RegularizationConfig,
    RunConfig,
    TrainingConfig,
    to_plain,
)
from ivar_vae.data import load_data_config, load_metadata, load_normalization, load_split
from ivar_vae.evaluation import EvaluationResult, Evaluator
from ivar_vae.losses import kl_divergence, mmd, reconstruction_loss
from ivar_vae.models import InfoVAE, make_model, parameter_count
from ivar_vae.representations import prepare_input
from ivar_vae.types import Normalization, TrainBatch

TRAINING_STREAMS = ("model", "shuffle", "latent")


def stream_key(seed: int, stream: str):
    """The root key of one random stream of a training run."""
    return jr.fold_in(jr.PRNGKey(seed), TRAINING_STREAMS.index(stream))


@dataclass(frozen=True)
class Objective:
    """Everything that defines the loss of a run. Hashable, so static under JIT."""

    model: ModelConfig
    regularization: RegularizationConfig
    normalization: Normalization


def loss_fn(model: InfoVAE, batch: TrainBatch, key, objective: Objective):
    """The InfoVAE objective on one minibatch. Returns ``(loss, metrics)``.

    ``batch`` is a :class:`TrainBatch`: observed flux and IVAR only. The noiseless
    spectra and the intrinsic parameter are not available here.
    """
    key_latent, key_prior = jr.split(key)
    normalization, regularization = objective.normalization, objective.regularization

    x = prepare_input(
        batch.flux_obs,
        batch.ivar,
        objective.model.input_representation,
        normalization.mean_train_ivar,
        normalization.continuum,
    )
    mean, logvar = jax.vmap(model.encode)(x)
    # One posterior draw per observation: the decoder is trained on sampled latents.
    latent = mean + jnp.exp(0.5 * logvar) * jr.normal(key_latent, mean.shape)
    prediction = jax.vmap(model.decode)(latent)

    reconstruction, metrics = reconstruction_loss(prediction, batch, objective.model, normalization)
    kl = kl_divergence(mean, logvar)
    discrepancy = mmd(
        latent,
        jr.normal(key_prior, latent.shape),
        regularization.mmd_bandwidth,
        regularization.mmd_estimator,
    )
    loss = reconstruction + regularization.beta_kl * kl + regularization.lambda_mmd * discrepancy
    metrics = {
        "loss": loss,
        "reconstruction": reconstruction,
        **metrics,
        "kl": kl,
        "mmd": discrepancy,
        "weighted_kl": regularization.beta_kl * kl,
        "weighted_mmd": regularization.lambda_mmd * discrepancy,
    }
    return loss, metrics


def make_optimizer(training: TrainingConfig) -> optax.GradientTransformation:
    return optax.adam(training.learning_rate)


def _step(model: InfoVAE, opt_state, batch: TrainBatch, key, objective: Objective, optimizer):
    (_, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        model, batch, key, objective
    )
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
    model = eqx.apply_updates(model, updates)
    metrics["grad_norm"] = optax.tree.norm(grads)
    return model, opt_state, metrics


# One gradient update. ``key`` is ``step_key(seed, step)``.
train_step = eqx.filter_jit(_step)


def step_key(seed: int, step):
    """The key of one optimization step."""
    return jr.fold_in(stream_key(seed, "latent"), step)


@eqx.filter_jit
def train_steps(
    model: InfoVAE,
    opt_state,
    data: TrainBatch,
    batch_indices,
    first_step,
    latent_key,
    objective: Objective,
    optimizer,
):
    """Consecutive gradient updates in one compiled call.

    ``batch_indices`` has shape ``(n_steps, batch_size)`` and indexes the rows of
    ``data``, which holds the whole training split on the device. Step ``k`` uses the key
    ``fold_in(latent_key, first_step + k)``. Returns the model, the optimizer state and
    every metric as an array over the steps. Identical to calling :func:`train_step`
    once per row.
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)

    def body(carry, inputs):
        params, opt_state = carry
        indices, step = inputs
        batch = TrainBatch(data.flux_obs[indices], data.ivar[indices])
        model, opt_state, metrics = _step(
            eqx.combine(params, static),
            opt_state,
            batch,
            jr.fold_in(latent_key, step),
            objective,
            optimizer,
        )
        return (eqx.filter(model, eqx.is_inexact_array), opt_state), metrics

    steps = first_step + jnp.arange(batch_indices.shape[0])
    (params, opt_state), metrics = jax.lax.scan(body, (params, opt_state), (batch_indices, steps))
    return eqx.combine(params, static), opt_state, metrics


def epoch_batch_indices(n: int, batch_size: int, seed: int, epoch: int, shuffle: bool = True):
    """Row indices of every minibatch of one epoch, shape ``(n // batch_size, batch_size)``.

    A function of ``(seed, epoch)`` alone, so every model with the same seed sees the
    same minibatches in the same order. The incomplete last batch is dropped.
    """
    n_steps = n // batch_size
    if shuffle:
        order = jr.permutation(jr.fold_in(stream_key(seed, "shuffle"), epoch), n)
    else:
        order = jnp.arange(n)
    return order[: n_steps * batch_size].reshape(n_steps, batch_size)


class MetricAccumulator:
    """Averages per-step metrics over fixed intervals of steps."""

    def __init__(self, every: int):
        self.every = every
        self._sums: dict[str, float] = {}
        self._count = 0

    def add(self, step_metrics: dict[str, np.ndarray], first_step: int) -> list[tuple[int, dict]]:
        """Add consecutive steps starting after ``first_step`` completed steps.

        Returns ``(step, averages)`` for every interval that closes, where ``step`` is the
        number of completed steps at the end of the interval.
        """
        closed = []
        n_steps = len(next(iter(step_metrics.values())))
        for k in range(n_steps):
            for name, series in step_metrics.items():
                self._sums[name] = self._sums.get(name, 0.0) + float(series[k])
            self._count += 1
            completed = first_step + k + 1
            if completed % self.every == 0:
                closed.append((completed, {n: s / self._count for n, s in self._sums.items()}))
                self._sums, self._count = {}, 0
        return closed


def _append_csv(path: Path, row: dict) -> None:
    """Append one row, writing the header first if the file is new."""
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def save_result(result: EvaluationResult, run_dir: Path, name: str) -> None:
    """Write one evaluation: metrics as JSON, per-observation predictions as arrays."""
    _write_json(
        run_dir / "metrics" / f"{name}_final.json",
        {"metrics": result.metrics, "oracle": result.oracle, "details": result.details},
    )
    np.savez_compressed(
        run_dir / "predictions" / f"{name}.npz", **result.predictions, **result.prior
    )
    if result.sensitivity:
        np.savez_compressed(
            run_dir / "predictions" / f"sensitivity_{name}.npz", **result.sensitivity
        )


def load_result(run_dir: str | Path, name: str) -> EvaluationResult:
    """Read back an evaluation written by :func:`save_result`."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "metrics" / f"{name}_final.json").read_text())
    with np.load(run_dir / "predictions" / f"{name}.npz") as archive:
        arrays = {key: archive[key] for key in archive.files}
    prior = {key: value for key, value in arrays.items() if key.startswith("prior_")}
    predictions = {key: value for key, value in arrays.items() if not key.startswith("prior_")}
    sensitivity = {}
    path = run_dir / "predictions" / f"sensitivity_{name}.npz"
    if path.is_file():
        with np.load(path) as archive:
            sensitivity = {key: archive[key] for key in archive.files}
    return EvaluationResult(
        summary["metrics"], summary["oracle"], summary["details"], predictions, prior, sensitivity
    )


SPLIT_NAMES = {"val": "validation", "test": "test"}


def figure_context(
    run: RunConfig, dataset_name: str, split: str, n_spectra: int, when: str
) -> dict:
    """What a per-run figure needs to label itself."""
    return {
        "model_name": run.model.name,
        "model_id": run.model.model_id,
        "dataset_name": dataset_name,
        "split": SPLIT_NAMES.get(split, split),
        "n_spectra": n_spectra,
        "seed": run.seed,
        "when": when,
    }


def run_training(run: RunConfig, resume: bool = False, verbose: bool = True) -> dict:
    """Train one model from a resolved configuration and evaluate it on validation data.

    Writes the run directory described in the README (configuration, checkpoints,
    metric histories, predictions and figures) and returns the final validation metrics.
    """
    from ivar_vae import plotting  # imported here: Matplotlib is not needed to import this module

    started = time.time()
    out = Path(run.output)
    for sub in ("checkpoints", "metrics", "predictions", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        if verbose:
            print(message, flush=True)

    # ---- data, benchmark and evaluation settings ------------------------------------
    data_config = load_data_config(run.dataset)
    normalization = load_normalization(run.dataset)
    data_metadata = load_metadata(run.dataset)
    train = load_split(run.dataset, "train")
    val = load_split(run.dataset, "val")
    eval_config = (
        EvaluationConfig.from_yaml(run.eval_config) if run.eval_config else EvaluationConfig()
    )
    benchmark = load_benchmark(run.benchmarks, val) if run.benchmarks else None

    # ---- model, optimizer, objective ------------------------------------------------
    training = run.training
    if not training.drop_last:
        raise ValueError("drop_last must be true: every step uses a full minibatch")
    spec = checkpointing.model_spec(
        run.model, run.architecture, n_pixels=data_config.n_pixels, continuum=data_config.continuum
    )
    objective = Objective(run.model, run.regularization, normalization)
    optimizer = make_optimizer(training)
    state_path = out / "checkpoints" / "training_state.eqx"
    wandb_id_path = out / "wandb_run_id.txt"

    step = epoch = 0
    resumed = resume and state_path.is_file()
    if resumed:
        model, opt_state, header = checkpointing.load_training_state(state_path, optimizer, spec)
        if header["seed"] != run.seed:
            raise ValueError(f"{state_path} belongs to seed {header['seed']}, not {run.seed}")
        step, epoch = header["step"], header["epoch"]
        say(f"resumed from {state_path} at epoch {epoch}, step {step}")
    else:
        model = make_model(
            run.model,
            run.architecture,
            n_pixels=data_config.n_pixels,
            continuum=data_config.continuum,
            key=stream_key(run.seed, "model"),
        )
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        for stale in ("training_history.csv", "validation_history.csv"):
            (out / "metrics" / stale).unlink(missing_ok=True)

    batch = train.train_batch()
    data = TrainBatch(jnp.asarray(batch.flux_obs), jnp.asarray(batch.ivar))
    n_train = len(train)
    steps_per_epoch = n_train // training.batch_size
    total_steps = training.epochs * steps_per_epoch
    if run.max_steps is not None:
        total_steps = min(total_steps, run.max_steps)
    latent_key = stream_key(run.seed, "latent")

    if benchmark is not None:
        subset = benchmark.subset_indices
    else:
        seed, index = eval_config.stream_seed("subset")
        rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(index,)))
        size = min(eval_config.validation_subset_size, len(val))
        subset = np.sort(rng.choice(len(val), size=size, replace=False))
    periodic = Evaluator(
        val,
        data_config,
        normalization,
        eval_config,
        benchmark,
        indices=subset,
        n_draws=eval_config.posterior.mean_draws_training,
    )

    # ---- record what this run is -----------------------------------------------------
    n_parameters = parameter_count(model)
    resolved = {
        **to_plain(run),
        "run_name": run.run_name,
        "evaluation": to_plain(eval_config),
        "data": {
            "dataset_name": data_config.name,
            "dataset_version": data_config.version,
            "dataset_seed": data_config.data_seed,
            "dataset_checksum": data_metadata["splits"]["train"]["sha256"],
            "validation_checksum": data_metadata["splits"]["val"]["sha256"],
            "n_train": n_train,
            "n_pixels": data_config.n_pixels,
            "mean_train_ivar": normalization.mean_train_ivar,
        },
        "derived": {
            "parameter_count": n_parameters,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "model_seed": run.seed,
            "evaluation_seed": eval_config.seed,
        },
    }
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    normalization.to_json(out / "normalization.json")
    environment = tracking.environment_metadata()
    metadata = {"status": "running", "started": started, "resumed": resumed, **environment}
    _write_json(out / "metadata.json", metadata)

    tracker = tracking.start_tracker(
        project=run.wandb.project,
        entity=run.wandb.entity,
        mode=run.wandb.mode,
        group=run.group,
        name=run.run_name,
        config={**resolved, "environment": environment},
        job_type="train",
        directory=out,
        resume_id=wandb_id_path.read_text().strip()
        if resumed and wandb_id_path.is_file()
        else None,
    )
    if tracker.run_id:
        wandb_id_path.write_text(tracker.run_id + "\n")
    say(
        f"{run.run_name} on {data_config.name}: {n_parameters:,} parameters, "
        f"{total_steps:,} steps ({steps_per_epoch} per epoch), output {out}"
    )

    # ---- training ----------------------------------------------------------------------
    accumulator = MetricAccumulator(run.logging.train_every_steps)
    logging = run.logging

    def save_state() -> None:
        checkpointing.save_training_state(
            state_path, model, opt_state, spec, step=step, epoch=epoch, seed=run.seed
        )

    while step < total_steps:
        indices = epoch_batch_indices(
            n_train, training.batch_size, run.seed, epoch, training.shuffle
        )[: total_steps - step]
        model, opt_state, step_metrics = train_steps(
            model, opt_state, data, indices, jnp.asarray(step), latent_key, objective, optimizer
        )
        step_metrics = {name: np.asarray(series) for name, series in step_metrics.items()}
        if not all(np.all(np.isfinite(series)) for series in step_metrics.values()):
            bad = sorted(n for n, s in step_metrics.items() if not np.all(np.isfinite(s)))
            metadata.update(status="failed", error=f"non-finite training metrics: {bad}")
            _write_json(out / "metadata.json", metadata)
            tracker.finish()
            raise FloatingPointError(f"non-finite training metrics at epoch {epoch}: {bad}")

        pending = []
        for completed, averages in accumulator.add(step_metrics, step):
            record = {
                **{f"train/{name}": value for name, value in averages.items()},
                "train/learning_rate": training.learning_rate,
                "train/epoch": completed / steps_per_epoch,
            }
            _append_csv(out / "metrics" / "training_history.csv", {"step": completed, **record})
            pending.append((completed, record))
        step += indices.shape[0]
        epoch += 1

        record, figures = {"epoch": epoch}, {}
        if epoch % logging.validation_every_epochs == 0 or step >= total_steps:
            result = periodic(model)
            record.update(result.flat("val"))
            _append_csv(
                out / "metrics" / "validation_history.csv", {"epoch": epoch, "step": step, **record}
            )
            if tracker.active and epoch % logging.figures_every_epochs == 0:
                context = figure_context(
                    run, data_config.name, "val", len(subset), f"epoch {epoch}"
                )
                figures = plotting.vae_figures(result, context)
            alpha_rmse = result.metrics["reconstruction/posterior_mean/alpha_rmse"]
            say(
                f"epoch {epoch:>4}  step {step:>6}  loss {step_metrics['loss'].mean():.5f}  "
                f"val alpha RMSE {alpha_rmse:.4f}"
                + (
                    f"  (Bayes {result.oracle['bayes_alpha_rmse']:.4f})"
                    if "bayes_alpha_rmse" in result.oracle
                    else ""
                )
            )

        # Records that share a step are merged, so each step is committed once.
        for completed, train_record in pending:
            if completed == step:
                record.update(train_record)
            else:
                tracker.log(train_record, completed)
        tracker.log(record, step, figures)
        for fig in figures.values():
            plotting.plt.close(fig)

        if epoch % logging.checkpoint_every_epochs == 0 and step < total_steps:
            checkpointing.save_model(out / "checkpoints" / f"epoch{epoch:04d}.eqx", model, spec)
            save_state()

    # ---- final checkpoint and full validation ---------------------------------------
    final_path = out / "checkpoints" / "final.eqx"
    checkpointing.save_model(final_path, model, spec)
    save_state()
    reloaded, _ = checkpointing.load_model(final_path, spec)
    probe = jr.normal(jr.PRNGKey(0), (8, run.architecture.latent_dim))
    verified = bool(
        jnp.array_equal(jax.vmap(reloaded.decode)(probe).flux, jax.vmap(model.decode)(probe).flux)
    )
    if not verified:
        raise RuntimeError(f"{final_path} does not reproduce the model it was saved from")

    final = Evaluator(
        val,
        data_config,
        normalization,
        eval_config,
        benchmark,
        n_draws=eval_config.posterior.mean_draws_final,
    )
    result = final(model)
    # How much the answer still depends on the number of posterior draws.
    fewer = Evaluator(
        val,
        data_config,
        normalization,
        eval_config,
        benchmark,
        n_draws=eval_config.posterior.mean_draws_training,
    )(model)
    watched = (
        "reconstruction/posterior_mean/alpha_rmse",
        "reconstruction/posterior_mean/oracle_gap_mse",
        "reconstruction/alpha_rmse_high_snr",
    )
    result.details["monte_carlo_check"] = {
        "draws": [fewer.details["n_draws"], result.details["n_draws"]],
        **{k: [fewer.metrics[k], result.metrics[k]] for k in watched if k in result.metrics},
    }
    result.details["training"] = {"epochs": epoch, "steps": step}
    save_result(result, out, "validation")

    context = figure_context(run, data_config.name, "val", len(val), f"epoch {epoch}")
    figures = plotting.vae_figures(result, context)
    for name, fig in figures.items():
        plotting.save_figure(fig, out / "figures" / f"{name}.pdf")
    final_record = {f"final/{key}": value for key, value in result.flat("val").items()}
    tracker.log(final_record, step, figures if tracker.active else None)
    tracker.summary(final_record)
    for fig in figures.values():
        plotting.plt.close(fig)

    metadata.update(
        status="completed",
        finished=time.time(),
        elapsed_seconds=time.time() - started,
        checkpoint_verified=verified,
        wandb_run_id=tracker.run_id,
        wandb_url=tracker.url,
        epochs=epoch,
        steps=step,
    )
    _write_json(out / "metadata.json", metadata)
    tracker.finish()
    say(f"finished {run.run_name} in {metadata['elapsed_seconds']:.0f} s")
    return result.metrics


def load_run_config(run_dir: str | Path) -> tuple[RunConfig, dict]:
    """The resolved configuration a run was trained with, and the full saved record."""
    import dataclasses

    saved = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
    names = {f.name for f in dataclasses.fields(RunConfig)}
    return RunConfig.from_dict({key: saved[key] for key in names if key in saved}), saved


def evaluate_run(
    run_dir: str | Path,
    *,
    split: str = "val",
    dataset: str | Path | None = None,
    benchmarks: str | Path | None = None,
    eval_config: str | Path | None = None,
    checkpoint: str = "final",
    group: str = "final-evaluation-v1",
    wandb_mode: str | None = None,
    verbose: bool = True,
) -> dict:
    """Evaluate a saved checkpoint of a trained run on one split.

    Writes ``metrics/<split>_final.json``, ``predictions/<split>.npz`` and the figures
    under ``figures/<split>/``, and returns the metrics. The normalization saved with the
    run is used, and must agree with the dataset's: the constants fixed from the
    training split apply to every split.
    """
    from ivar_vae import plotting
    from ivar_vae.config import build_config

    run_dir = Path(run_dir)
    run, saved = load_run_config(run_dir)
    dataset = Path(dataset) if dataset is not None else Path(run.dataset)
    data_config = load_data_config(dataset)
    normalization = Normalization.from_json(run_dir / "normalization.json")
    if normalization != load_normalization(dataset):
        raise ValueError(
            f"{dataset} has a different normalization from the one {run_dir} was trained with"
        )
    data = load_split(dataset, split)
    benchmark = load_benchmark(benchmarks, data) if benchmarks is not None else None
    settings = (
        EvaluationConfig.from_yaml(eval_config)
        if eval_config is not None
        else build_config(EvaluationConfig, saved["evaluation"], "saved evaluation config")
    )

    spec = checkpointing.model_spec(
        run.model, run.architecture, n_pixels=data_config.n_pixels, continuum=data_config.continuum
    )
    path = Path(checkpoint)
    if not path.is_file():
        path = run_dir / "checkpoints" / f"{checkpoint}.eqx"
    model, _ = checkpointing.load_model(path, spec)

    result = Evaluator(
        data,
        data_config,
        normalization,
        settings,
        benchmark,
        n_draws=settings.posterior.mean_draws_final,
    )(model)
    result.details["checkpoint"] = str(path)
    name = SPLIT_NAMES.get(split, split)
    for sub in ("metrics", "predictions"):
        (run_dir / sub).mkdir(exist_ok=True)
    save_result(result, run_dir, name)

    context = figure_context(run, data_config.name, split, len(data), f"checkpoint {path.stem}")
    figures = plotting.vae_figures(result, context)
    for figure_name, fig in figures.items():
        plotting.save_figure(fig, run_dir / "figures" / name / f"{figure_name}.pdf")

    mode = wandb_mode or run.wandb.mode
    tracker = tracking.start_tracker(
        project=run.wandb.project,
        entity=run.wandb.entity,
        mode=mode,
        group=group,
        name=f"{run.run_name}-{split}",
        config={**saved, "evaluated_split": split, "checkpoint": str(path)},
        job_type="eval",
        directory=run_dir,
    )
    record = {f"final/{key}": value for key, value in result.flat(split).items()}
    tracker.log(record, 0, figures if tracker.active else None)
    tracker.summary(record)
    tracker.finish()
    for fig in figures.values():
        plotting.plt.close(fig)
    if verbose:
        alpha_rmse = result.metrics["reconstruction/posterior_mean/alpha_rmse"]
        print(
            f"{run.run_name} on {data_config.name}/{split}: alpha RMSE {alpha_rmse:.4f}", flush=True
        )
    return result.metrics
