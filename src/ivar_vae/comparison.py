"""Cross-run comparison: the summary tables, the paired statistics and the final figures.

Three sources of uncertainty are kept apart:

- **training**: the spread of a metric across training seeds (mean ± sample standard
  deviation in the tables), and Welch's t-test across seeds for each ablation step;
- **finite evaluation data**: a paired bootstrap over observations, using each
  observation's loss averaged over seeds, so it measures how much a difference between
  two models depends on which spectra happened to be evaluated. It holds the trained
  networks fixed, so it says nothing about how a retrained network would differ;
- **posterior sampling**: repeated posterior draws with independent evaluation noise,
  recorded with each run as the spread of the population statistics over repeats.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from ivar_vae import metrics
from ivar_vae.config import MODEL_NAMES, PRIMARY_MODEL_NAMES, EvaluationConfig
from ivar_vae.evaluation import EvaluationResult
from ivar_vae.training import SPLIT_NAMES, load_result

MODEL_LABELS = {
    "flux_only": "A — Flux only",
    "loss_ivar": "B — IVAR loss",
    "input_ivar": "C — Input IVAR",
    "weighted_input": "D — Weighted input",
    "joint_ivar": "E — Joint IVAR",
    "weighted_output": "F — Weighted input and output",
}
ABLATION_STEPS = (
    ("flux_only", "loss_ivar", "A → B", "weight the loss by IVAR"),
    ("loss_ivar", "input_ivar", "B → C", "give IVAR to the encoder"),
    ("input_ivar", "weighted_input", "C → D", "weight the input flux by IVAR"),
    ("weighted_input", "joint_ivar", "D → E", "also reconstruct IVAR"),
    ("weighted_input", "weighted_output", "D → F", "reconstruct weighted flux and IVAR"),
    ("joint_ivar", "weighted_output", "E → F", "switch to weighted flux and linear IVAR targets"),
)

# Metrics for which each step is tested against the variation between training seeds:
# column label, metric key, factor applied before printing, decimals.
SEED_LEVEL_METRICS = (
    ("α RMSE", "reconstruction/posterior_mean/alpha_rmse", 1.0, 4),
    ("oracle gap (MSE × 10⁴)", "reconstruction/posterior_mean/oracle_gap_mse", 1e4, 2),
    ("ensemble response RMSE (× 10³)", "sensitivity/ensemble/response_rmse_vs_oracle", 1e3, 2),
)

Runs = dict[str, list[EvaluationResult]]


def _models_for_dataset(dataset: str) -> tuple[str, ...]:
    return MODEL_NAMES if dataset == "regional_snr" else PRIMARY_MODEL_NAMES


def gather(
    runs_dir: str | Path,
    dataset: str,
    seeds: Sequence[int],
    split: str = "val",
    *,
    models: Sequence[str] | None = None,
) -> tuple[Runs, dict, list[str]]:
    """Load the saved evaluations of every model and seed of one dataset.

    Returns the runs, a context describing them for figure captions, and the list of
    expected run directories that have no evaluation of this split.
    """
    name = SPLIT_NAMES.get(split, split)
    runs: Runs = {}
    missing, found_seeds = [], set()
    for model in _models_for_dataset(dataset) if models is None else models:
        for seed in seeds:
            run_dir = Path(runs_dir) / dataset / model / f"seed{seed}"
            if not (run_dir / "metrics" / f"{name}_final.json").is_file():
                missing.append(str(run_dir))
                continue
            runs.setdefault(model, []).append(load_result(run_dir, name))
            found_seeds.add(seed)
    if not runs:
        raise FileNotFoundError(f"no {name} evaluations found under {Path(runs_dir) / dataset}")
    first = next(iter(runs.values()))[0]
    context = {
        "dataset_name": dataset,
        "split": name,
        "n_spectra": int(first.details["n_spectra"]),
        "seeds": sorted(found_seeds),
    }
    return runs, context, missing


def _seed_values(results: list[EvaluationResult], key: str) -> np.ndarray:
    return np.array([result.metrics.get(key, np.nan) for result in results], dtype=float)


def _cell(values: np.ndarray, digits: int = 4) -> str:
    """Mean ± sample standard deviation over seeds.

    The spread is the unbiased estimate (``ddof=1``), which with three seeds is 22% larger
    than the population formula. A spread too small to show at ``digits`` decimals is
    given to one significant figure rather than printed as zero.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return "n/a"
    if values.size == 1:
        return f"{values[0]:.{digits}f}"
    spread = values.std(ddof=1)
    spread_digits = digits
    if 0 < spread < 0.5 * 10.0**-digits:
        spread_digits = int(np.ceil(-np.log10(spread) - 1e-9))
    return f"{values.mean():.{digits}f} ± {spread:.{spread_digits}f}"


def _model_rows(runs: Runs, columns: dict[str, tuple[str, int]]) -> list[dict]:
    rows = []
    for model in MODEL_NAMES:
        if model not in runs:
            continue
        row = {"model": MODEL_LABELS[model]}
        for header, (key, digits) in columns.items():
            row[header] = _cell(_seed_values(runs[model], key), digits)
        rows.append(row)
    return rows


def _reference(runs: Runs) -> dict:
    """Oracle reference values, identical for every run of a dataset."""
    return next(iter(runs.values()))[0].oracle


def table_reconstruction(runs: Runs) -> list[dict]:
    """Table 1: intrinsic reconstruction accuracy of the posterior-mean estimate."""
    oracle = _reference(runs)
    prefix = "reconstruction/posterior_mean"
    columns = {
        "α RMSE ↓": (f"{prefix}/alpha_rmse", 4),
        "intrinsic flux RMSE ↓": (f"{prefix}/flux_rmse", 4),
        "excess α MSE ↓": (f"{prefix}/excess_alpha_mse", 6),
        "oracle gap (MSE) ↓": (f"{prefix}/oracle_gap_mse", 6),
        "manifold RMSE ↓": (f"{prefix}/manifold_rmse", 4),
    }
    reference = {
        "model": "Bayesian oracle",
        "α RMSE ↓": f"{oracle['bayes_alpha_rmse']:.4f}",
        "intrinsic flux RMSE ↓": f"{oracle['bayes_flux_rmse']:.4f}",
        "excess α MSE ↓": "0",
        "oracle gap (MSE) ↓": "0",
        "manifold RMSE ↓": "0",
    }
    return [reference, *_model_rows(runs, columns)]


def table_by_snr(runs: Runs) -> list[dict]:
    """Table 2: alpha RMSE of the posterior-mean estimate by effective S/N."""
    oracle = _reference(runs)
    columns = {
        f"{label} S/N α RMSE ↓": (f"reconstruction/alpha_rmse_{label}_snr", 4)
        for label in metrics.SNR_CATEGORIES
    }
    reference = {"model": "Bayesian oracle"}
    for label in metrics.SNR_CATEGORIES:
        value = oracle.get(f"bayes_alpha_rmse_{label}_snr")
        reference[f"{label} S/N α RMSE ↓"] = "n/a" if value is None else f"{value:.4f}"
    return [reference, *_model_rows(runs, columns)]


def table_population(runs: Runs, kind: str) -> list[dict]:
    """Table 3: recovery of the intrinsic population by posterior or prior samples."""
    oracle = _reference(runs)
    prefix = f"population/{kind}"
    columns = {
        "Wasserstein-1 ↓": (f"{prefix}/alpha_w1", 4),
        "dispersion ratio → 1": (f"{prefix}/dispersion_ratio", 3),
        "manifold RMSE ↓": (f"{prefix}/manifold_rmse", 4),
        "outside [0, 1] ↓": (f"{prefix}/out_of_range_fraction", 4),
        "line-flux sum RMSE ↓": (f"{prefix}/line_flux_sum_rmse", 4),
    }
    if kind == "posterior":
        columns["dispersion ratio, low S/N → 1"] = (
            "population/posterior_low_snr/dispersion_ratio",
            3,
        )
        columns["90% interval coverage"] = ("calibration/coverage_90", 3)
        columns["posterior std / exact"] = ("calibration/posterior_std_ratio", 2)
        reference = {
            "model": "Exact posterior samples",
            "Wasserstein-1 ↓": f"{oracle['posterior_alpha_w1']:.4f}",
            "dispersion ratio → 1": f"{oracle['posterior_dispersion_ratio']:.3f}",
            "manifold RMSE ↓": "0",
            "outside [0, 1] ↓": "0",
            "line-flux sum RMSE ↓": "0",
            "dispersion ratio, low S/N → 1": f"{oracle.get('posterior_low_snr_dispersion_ratio', float('nan')):.3f}",
            "90% interval coverage": f"{_seed_values(next(iter(runs.values())), 'calibration/coverage_90_expected')[0]:.3f}",
            "posterior std / exact": "1",
        }
    else:
        reference = {
            "model": "Intrinsic truth (this sample)",
            "Wasserstein-1 ↓": f"{oracle['truth_alpha_w1']:.4f}",
            "dispersion ratio → 1": f"{oracle['truth_dispersion_ratio']:.3f}",
            "manifold RMSE ↓": "0",
            "outside [0, 1] ↓": "0",
            "line-flux sum RMSE ↓": "0",
        }
    return [reference, *_model_rows(runs, columns)]


def table_sensitivity(runs: Runs) -> list[dict]:
    """Table 4: response to IVAR with the flux held fixed."""
    columns = {
        "absolute sensitivity RMSE ↓": ("sensitivity/alpha_rmse_vs_oracle", 4),
        "centred response RMSE ↓": ("sensitivity/response_rmse_vs_oracle", 4),
        "response amplitude": ("sensitivity/response_amplitude", 3),
        "ensemble response gain → 1": ("sensitivity/ensemble/response_gain", 3),
        "ensemble centred response RMSE ↓": ("sensitivity/ensemble/response_rmse_vs_oracle", 5),
        "log-std slope vs IVAR scale": ("sensitivity/absolute/log_std_slope", 3),
    }
    first = next(iter(runs.values()))
    amplitude = _seed_values(first, "sensitivity/oracle_response_amplitude")[0]
    slope = _seed_values(first, "sensitivity/absolute/oracle_log_std_slope")[0]
    reference = {
        "model": "Bayesian oracle",
        "absolute sensitivity RMSE ↓": "0",
        "centred response RMSE ↓": "0",
        "response amplitude": f"{amplitude:.3f}",
        "ensemble response gain → 1": "1",
        "ensemble centred response RMSE ↓": "0",
        "log-std slope vs IVAR scale": f"{slope:.3f}",
    }
    return [reference, *_model_rows(runs, columns)]


def table_latent(runs: Runs) -> list[dict]:
    """Supporting table: how each model uses its latent space.

    The KL of each latent dimension, sorted from the most to the least used within each
    run, because which dimension a model happens to use differs between seeds.
    """
    ordinals = ("most used", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
    rows = []
    for model in MODEL_NAMES:
        if model not in runs:
            continue
        per_seed = []
        for result in runs[model]:
            keys = sorted(
                key for key in result.metrics if key.startswith("latent/kl_per_dimension_")
            )
            per_seed.append(sorted((result.metrics[key] for key in keys), reverse=True))
        ordered = np.array(per_seed)
        row = {"model": MODEL_LABELS[model]}
        for k in range(ordered.shape[1]):
            row[f"KL, {ordinals[k]} dimension"] = _cell(ordered[:, k], 2)
        row["KL, total"] = _cell(ordered.sum(axis=1), 2)
        row["posterior std, min"] = _cell(_seed_values(runs[model], "latent/posterior_std_min"), 4)
        row["IVAR log RMSE"] = _cell(_seed_values(runs[model], "joint/ivar_log_rmse"), 4)
        rows.append(row)
    return rows


def table_ivar_reconstruction(runs: Runs) -> list[dict]:
    """Accuracy of the IVAR decoded at the posterior latent mean against measured IVAR."""
    return _model_rows(
        runs,
        {
            "log IVAR RMSE ↓": ("joint/ivar_log_rmse", 4),
            "mean absolute relative IVAR error ↓": ("joint/ivar_relative_error", 4),
        },
    )


def table_flux_recovery(results: list[EvaluationResult]) -> list[dict]:
    """Rates averaged across seeds and worst observed values for Model F's flux inversion."""
    rows = []
    for source, label in (
        ("decoder_at_mean", "Decoder at posterior latent mean"),
        ("posterior", "Decoded posterior draws"),
        ("prior", "Decoded prior draws"),
    ):
        prefix = f"recovery/{source}"
        minimum = _seed_values(results, f"{prefix}/min_norm_ivar").min()
        floored = _seed_values(results, f"{prefix}/floor_fraction").mean()
        nonfinite = _seed_values(results, f"{prefix}/nonfinite_flux_fraction").mean()
        maximum = _seed_values(results, f"{prefix}/max_abs_centered_flux").max()
        rows.append(
            {
                "decoded spectra": label,
                "minimum predicted normalized IVAR": f"{minimum:.3g}",
                "pixels below IVAR floor (%)": f"{100 * floored:.4g}",
                "nonfinite flux pixels (%)": f"{100 * nonfinite:.4g}",
                "maximum |recovered flux − continuum|": f"{maximum:.4g}",
            }
        )
    return rows


def table_calibration(runs: Runs, eval_config: EvaluationConfig) -> list[dict]:
    """Supporting table: posterior calibration of individual spectra, by effective S/N.

    For each S/N category: the coverage of the central credible interval, and the median
    ratio of the model's posterior standard deviation of alpha to the exact one. A model
    can have the right posterior width and still under-cover if its posterior is centred
    in the wrong place.
    """
    level = eval_config.posterior.credible_level
    percent = round(100 * level)
    first = next(iter(runs.values()))[0]
    expected = metrics.expected_interval_coverage(first.details["n_draws"], level)
    reference = {"model": "Exact posterior"}
    for label in metrics.SNR_CATEGORIES:
        reference[f"{percent}% coverage, {label} S/N"] = f"{expected:.3f}"
    for label in metrics.SNR_CATEGORIES:
        reference[f"std / exact, {label} S/N"] = "1"
    rows = [reference]
    for model in MODEL_NAMES:
        if model not in runs:
            continue
        coverage = {label: [] for label in metrics.SNR_CATEGORIES}
        ratio = {label: [] for label in metrics.SNR_CATEGORIES}
        for result in runs[model]:
            p = result.predictions
            category = metrics.snr_category(
                p["effective_snr"], eval_config.snr.low_snr_max, eval_config.snr.medium_snr_max
            )
            covered = metrics.rank_covered(p["posterior_rank"], level)
            width = p["alpha_posterior_std"] / p["sigma_post_exact"]
            for index, label in enumerate(metrics.SNR_CATEGORIES):
                select = category == index
                coverage[label].append(covered[select].mean() if select.any() else np.nan)
                ratio[label].append(np.median(width[select]) if select.any() else np.nan)
        row = {"model": MODEL_LABELS[model]}
        for label in metrics.SNR_CATEGORIES:
            row[f"{percent}% coverage, {label} S/N"] = _cell(np.array(coverage[label]), 3)
        for label in metrics.SNR_CATEGORIES:
            row[f"std / exact, {label} S/N"] = _cell(np.array(ratio[label]), 2)
        rows.append(row)
    return rows


def _fast_w1(alpha: np.ndarray, alpha_range: tuple[float, float]) -> float:
    """Wasserstein-1 distance to the uniform population; equal to ``metrics.alpha_w1``."""
    lo, hi = alpha_range
    reference = lo + (hi - lo) * (np.arange(alpha.size) + 0.5) / alpha.size
    return float(np.mean(np.abs(np.sort(alpha) - reference)))


def _interval(result: dict, scale: float = 1.0, digits: int = 6) -> str:
    return (
        f"{scale * result['mean']:+.{digits}f} "
        f"[{scale * result['lo']:+.{digits}f}, {scale * result['hi']:+.{digits}f}]"
    )


def pairwise_ablation(runs: Runs, eval_config: EvaluationConfig) -> tuple[list[dict], dict]:
    """Table 5: the change in each error when one modeling decision is added.

    Every difference is the new model's error minus the previous model's, so a negative
    value is an improvement. The 95% intervals come from a paired bootstrap over
    observations, with each observation's loss averaged over training seeds.
    """
    n_resamples = eval_config.bootstrap.n_resamples
    seed, stream = eval_config.stream_seed("bootstrap")
    first = next(iter(runs.values()))[0]
    alpha_range = tuple(first.details["alpha_range"])
    truth = first.predictions["alpha_true"]
    n = truth.size

    squared_error, samples, response_error = {}, {}, {}
    for model, results in runs.items():
        squared_error[model] = np.mean(
            [(r.predictions["alpha_posterior_mean"] - truth) ** 2 for r in results], axis=0
        )
        # One posterior draw per observation and seed (the first repeat).
        samples[model] = np.stack([r.predictions["alpha_posterior_samples"][0] for r in results])
        if results[0].sensitivity:
            errors = []
            for r in results:
                vae, oracle = (
                    r.sensitivity["ensemble_alpha_vae"],
                    r.sensitivity["ensemble_alpha_oracle"],
                )
                centre = oracle.shape[1] // 2
                difference = (vae - vae[:, [centre]]) - (oracle - oracle[:, [centre]])
                errors.append(np.mean(difference**2, axis=1))
            response_error[model] = np.mean(errors, axis=0)

    # Population error under resampling of observations: every model sees the same resamples.
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(stream, 0)))
    index = rng.integers(0, n, size=(n_resamples, n))
    w1 = {
        model: np.array([_fast_w1(draw, alpha_range) for draw in draws]).mean()
        for model, draws in samples.items()
    }
    w1_boot = {
        model: np.array(
            [[_fast_w1(draw[rows], alpha_range) for draw in draws] for rows in index]
        ).mean(axis=1)
        for model, draws in samples.items()
    }

    rows, details = [], {}
    for k, (old, new, label, change) in enumerate(ABLATION_STEPS, start=1):
        if old not in runs or new not in runs:
            continue
        step_rng = np.random.default_rng(
            np.random.SeedSequence(entropy=seed, spawn_key=(stream, k))
        )
        reconstruction = metrics.paired_bootstrap(
            squared_error[new] - squared_error[old], n_resamples, step_rng
        )
        # Resampling inflates every W1 a little, so the interval is the spread of the
        # resampled differences around their own mean, centred on the estimate.
        difference = w1_boot[new] - w1_boot[old]
        estimate = float(w1[new] - w1[old])
        spread = np.quantile(difference, [0.025, 0.975]) - difference.mean()
        population = {
            "mean": estimate,
            "lo": float(estimate + spread[0]),
            "hi": float(estimate + spread[1]),
            "level": 0.95,
        }
        rmse_old, rmse_new = np.sqrt(squared_error[old].mean()), np.sqrt(squared_error[new].mean())
        row = {
            "comparison": label,
            "change": change,
            "α RMSE: old → new": f"{rmse_old:.4f} → {rmse_new:.4f}",
            "Δ α MSE [95% CI]": _interval(reconstruction),
            "Δ posterior-sample W1 [95% CI]": _interval(population, digits=4),
        }
        details[label] = {"reconstruction_mse": reconstruction, "population_w1": population}
        if old in response_error and new in response_error:
            sensitivity = metrics.paired_bootstrap(
                response_error[new] - response_error[old], n_resamples, step_rng
            )
            row["Δ ensemble response MSE [95% CI]"] = _interval(sensitivity, digits=7)
            details[label]["ensemble_response_mse"] = sensitivity
        rows.append(row)
    return rows, details


def _welch_p(old: np.ndarray, new: np.ndarray) -> str:
    """Two-sided p-value of Welch's unequal-variance t-test between per-seed values."""
    if old.size < 2 or new.size < 2:
        return "n/a"
    var_old, var_new = old.var(ddof=1) / old.size, new.var(ddof=1) / new.size
    if var_old + var_new == 0:  # both models identical over seeds: nothing to test against
        return "n/a"
    t = (new.mean() - old.mean()) / np.sqrt(var_old + var_new)
    dof = (var_old + var_new) ** 2 / (var_old**2 / (old.size - 1) + var_new**2 / (new.size - 1))
    p = float(2 * stats.t.sf(abs(t), dof))
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def seed_level_ablation(runs: Runs) -> list[dict]:
    """Each ablation step measured against the variation between training seeds.

    Table 5 holds the trained networks fixed and resamples the evaluation spectra. This
    table asks the complementary question: is the difference between two models larger
    than the difference between two trainings of the same model? For each metric it gives
    the range over seeds of the previous and of the new model, the difference of their
    means (new minus previous), and the two-sided p-value of Welch's t-test across seeds.
    With a few seeds per model the test has little power, so a large p-value does not
    show that two models are equal.
    """
    rows = []
    for old, new, label, _ in ABLATION_STEPS:
        if old not in runs or new not in runs:
            continue
        row = {"comparison": label}
        for name, key, scale, digits in SEED_LEVEL_METRICS:
            a = scale * _seed_values(runs[old], key)
            b = scale * _seed_values(runs[new], key)
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            row[f"{name}: range over seeds, old → new"] = (
                f"{a.min():.{digits}f}–{a.max():.{digits}f} → "
                f"{b.min():.{digits}f}–{b.max():.{digits}f}"
            )
            row[f"Δ {name} (Welch p)"] = f"{b.mean() - a.mean():+.{digits}f} ({_welch_p(a, b)})"
        rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "_no rows_\n"
    headers = list(rows[0])
    for row in rows[1:]:
        headers += [key for key in row if key not in headers]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(row.get(key, "")) for key in headers) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    headers = list(rows[0])
    for row in rows[1:]:
        headers += [key for key in row if key not in headers]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def build_tables(runs: Runs, eval_config: EvaluationConfig) -> tuple[dict[str, list[dict]], dict]:
    """All tables of one dataset, keyed by a file-friendly name, and the bootstrap details."""
    pairwise, details = pairwise_ablation(runs, eval_config)
    tables = {
        "table1_reconstruction": table_reconstruction(runs),
        "table2_reconstruction_by_snr": table_by_snr(runs),
        "table3a_population_posterior": table_population(runs, "posterior"),
        "table3b_population_prior": table_population(runs, "prior"),
        "table5_pairwise_ablation": pairwise,
        "supporting_latent_usage": table_latent(runs),
    }
    if "sigma_post_exact" in next(iter(runs.values()))[0].predictions:
        tables["supporting_calibration_by_snr"] = table_calibration(runs, eval_config)
    if next(iter(runs.values()))[0].sensitivity:
        tables["table4_ivar_utilization"] = table_sensitivity(runs)
    if all(len(results) > 1 for results in runs.values()):
        tables["supporting_seed_level_ablation"] = seed_level_ablation(runs)
    if "weighted_output" in runs:
        tables["supporting_ivar_reconstruction"] = table_ivar_reconstruction(runs)
        tables["supporting_flux_recovery"] = table_flux_recovery(runs["weighted_output"])
    return {name: tables[name] for name in TABLE_TITLES if name in tables}, details


TABLE_TITLES = {
    "table1_reconstruction": "Table 1 — Intrinsic reconstruction accuracy (posterior-mean estimate)",
    "table2_reconstruction_by_snr": "Table 2 — Reconstruction accuracy by effective S/N",
    "table3a_population_posterior": "Table 3a — Intrinsic population recovery: decoded posterior samples",
    "table3b_population_prior": "Table 3b — Intrinsic population recovery: decoded prior samples",
    "table4_ivar_utilization": "Table 4 — IVAR utilization",
    "table5_pairwise_ablation": "Table 5 — Pairwise ablation: new model minus previous model",
    "supporting_seed_level_ablation": "Supporting — Ablation steps against training-seed variability",
    "supporting_calibration_by_snr": "Supporting — Posterior calibration by effective S/N",
    "supporting_latent_usage": "Supporting — Latent usage and IVAR reconstruction",
    "supporting_ivar_reconstruction": "Supporting — IVAR reconstruction accuracy",
    "supporting_flux_recovery": "Supporting — Stability of Model F flux recovery",
}


def write_comparison(
    runs_by_dataset: dict[str, Runs],
    contexts: dict[str, dict],
    eval_config: EvaluationConfig,
    output: str | Path,
    figure_format: str = "pdf",
    figures_dir: str | Path | None = None,
) -> dict:
    """Write tables, statistics and comparison figures for one or more datasets.

    Tables and ``summary.json`` go to ``output``; the figures go to ``figures_dir``, or to
    ``output`` when it is not given.
    """
    import matplotlib.pyplot as plt

    from ivar_vae import plotting

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures_dir = output if figures_dir is None else Path(figures_dir)
    summary: dict = {"datasets": {}}
    markdown = ["# Model comparison\n"]
    for dataset, runs in runs_by_dataset.items():
        context = contexts[dataset]
        tables, details = build_tables(runs, eval_config)
        prefix = f"{dataset}_" if len(runs_by_dataset) > 1 else ""
        label = plotting.DATASET_LABELS.get(dataset, dataset)
        seeds = ", ".join(str(seed) for seed in context["seeds"])
        markdown.append(
            f"## {label}\n\n{context['split'].capitalize()} split, {context['n_spectra']:,} spectra. "
            f"Training seeds {seeds}. Model entries are mean ± sample standard deviation over seeds.\n"
        )
        for name, rows in tables.items():
            write_csv(output / f"{prefix}{name}.csv", rows)
            markdown.append(f"### {TABLE_TITLES[name]}\n\n{to_markdown(rows)}")
        summary["datasets"][dataset] = {
            "context": context,
            "tables": tables,
            "bootstrap": details,
            "per_seed": {
                model: [result.metrics for result in results] for model, results in runs.items()
            },
            "oracle": _reference(runs),
        }

        figures = {
            "01_reconstruction_examples": plotting.plot_comparison_reconstructions(runs, context),
            "02_alpha_recovery": plotting.plot_comparison_alpha_recovery(runs, context),
            "04_alpha_population": plotting.plot_comparison_population(runs, context),
            "05_joint_line_fluxes": plotting.plot_comparison_line_fluxes(runs, context),
        }
        if next(iter(runs.values()))[0].sensitivity:
            figures["06_ivar_sensitivity"] = plotting.plot_comparison_ivar_sensitivity(
                runs, context
            )
        if "weighted_output" in runs:
            figures["07_flux_recovery"] = plotting.plot_weighted_flux_recovery(
                runs["weighted_output"], context
            )
        if len(runs_by_dataset) == 1:
            figures["03_error_vs_snr"] = plotting.plot_comparison_error_vs_snr(
                {dataset: runs}, contexts, include_flux="weighted_output" in runs
            )
        for name, fig in figures.items():
            plotting.save_figure(fig, figures_dir / f"{prefix}{name}.{figure_format}")
            plt.close(fig)
    if len(runs_by_dataset) > 1:
        fig = plotting.plot_comparison_error_vs_snr(runs_by_dataset, contexts)
        plotting.save_figure(fig, figures_dir / f"03_error_vs_snr.{figure_format}")
        plt.close(fig)

    (output / "tables.md").write_text("\n".join(markdown))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=_default) + "\n")
    return summary


def _default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def load_histories(
    runs_dir: str | Path,
    dataset: str,
    seeds: Sequence[int],
    name: str = "validation",
    *,
    models: Sequence[str] | None = None,
) -> dict[str, list[dict[str, np.ndarray]]]:
    """Per-epoch histories of every model and seed, as columns of numbers."""
    histories: dict[str, list[dict[str, np.ndarray]]] = {}
    for model in _models_for_dataset(dataset) if models is None else models:
        for seed in seeds:
            path = (
                Path(runs_dir) / dataset / model / f"seed{seed}" / "metrics" / f"{name}_history.csv"
            )
            if not path.is_file():
                continue
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            columns = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
            histories.setdefault(model, []).append(columns)
    return histories
