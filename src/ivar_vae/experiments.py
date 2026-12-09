"""Experiment grids: expanding a configuration into runs, and running them.

An experiment file lists blocks of runs (models x seeds, optionally swept over an
override) for one dataset each. Expanding it gives a manifest that records, for every
run, its model, data regime, seed, output directory, overrides, command line and
status. Each run is an independent ``scripts/train.py`` process, so the same manifest
serves a workstation with a few GPUs and a batch system alike.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ivar_vae.config import MODEL_NAMES, load_yaml

ROOT = Path(__file__).resolve().parents[2]

# Overrides a block may set or sweep, and the train.py flag each maps to.
OVERRIDE_FLAGS = {
    "epochs": "--epochs",
    "max_steps": "--max-steps",
    "regularization_scale": "--regularization-scale",
    "beta_kl": "--beta-kl",
    "lambda_mmd": "--lambda-mmd",
    "gamma_ivar": "--gamma-ivar",
}


@dataclass
class PlannedRun:
    """One training run of an experiment."""

    experiment: str
    group: str
    dataset: str
    model: str
    seed: int
    output: str
    overrides: dict = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    status: str = "pending"

    @property
    def label(self) -> str:
        extra = "".join(f" {key}={value:g}" for key, value in sorted(self.overrides.items()))
        return f"{self.dataset}/{self.model}/seed{self.seed}{extra}"


def run_status(output: str | Path) -> str:
    """``completed``, ``failed``, ``running`` (or interrupted) or ``pending``, from the run directory."""
    path = Path(output) / "metadata.json"
    if not path.is_file():
        return "pending"
    try:
        return json.loads(path.read_text()).get("status", "pending")
    except json.JSONDecodeError:
        return "pending"


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def plan_experiment(
    path: str | Path, wandb_mode: str | None = None
) -> tuple[dict, list[PlannedRun]]:
    """Expand an experiment file into its runs. Returns ``(experiment settings, runs)``."""
    raw = load_yaml(path)
    known = {"name", "description", "base", "eval_config", "defaults", "blocks"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown keys in {path}: {unknown}")
    name = raw["name"]
    base = raw.get("base", "configs/base.yaml")
    eval_config = raw.get("eval_config", "configs/evaluation.yaml")
    defaults = raw.get("defaults") or {}

    runs: list[PlannedRun] = []
    for block in raw["blocks"]:
        block = dict(block)
        group, dataset = block.pop("group"), block.pop("dataset")
        models, seeds = block.pop("models"), block.pop("seeds")
        pattern = block.pop("output")
        sweep = block.pop("sweep", None) or {}
        fixed = {**defaults, **block}
        bad = sorted((set(fixed) | set(sweep)) - set(OVERRIDE_FLAGS))
        if bad:
            raise ValueError(f"unknown overrides in {path}, group {group!r}: {bad}")
        bad_models = sorted(set(models) - set(MODEL_NAMES))
        if bad_models:
            raise ValueError(f"unknown models in {path}: {bad_models}")

        keys = sorted(sweep)
        for values in itertools.product(*(sweep[key] for key in keys)):
            swept = dict(zip(keys, values, strict=True))
            overrides = {**fixed, **swept}
            for model, seed in itertools.product(models, seeds):
                output = pattern.format(
                    dataset=dataset, model=model, seed=seed, group=group, **swept
                )
                command = [
                    sys.executable,
                    str(ROOT / "scripts" / "train.py"),
                    "--config", str(_resolve(base)),
                    "--model", str(ROOT / "configs" / "model" / f"{model}.yaml"),
                    "--dataset", str(ROOT / "data" / dataset),
                    "--eval-config", str(_resolve(eval_config)),
                    "--seed", str(seed),
                    "--group", group,
                    "--output", str(_resolve(output)),
                ]  # fmt: skip
                benchmarks = ROOT / "benchmarks" / dataset / "val"
                if dataset != "clean":
                    command += ["--benchmarks", str(benchmarks)]
                for key, value in sorted(overrides.items()):
                    command += [OVERRIDE_FLAGS[key], str(value)]
                if wandb_mode is not None:
                    command += ["--wandb-mode", wandb_mode]
                runs.append(
                    PlannedRun(
                        name, group, dataset, model, seed, str(_resolve(output)), overrides, command
                    )
                )
    outputs = [run.output for run in runs]
    if len(set(outputs)) != len(outputs):
        raise ValueError(f"{path} maps several runs to one output directory")
    for run in runs:
        run.status = run_status(run.output)
    return {"name": name, "description": raw.get("description", ""), "path": str(path)}, runs


def write_manifest(path: str | Path, experiment: dict, runs: list[PlannedRun]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**experiment, "updated": time.time(), "runs": [asdict(run) for run in runs]}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def execute(
    experiment: dict,
    runs: list[PlannedRun],
    manifest_path: str | Path,
    *,
    gpus: list[str],
    jobs_per_gpu: int = 1,
    skip_completed: bool = False,
    resume: bool = False,
    cpu_threads: int = 2,
) -> int:
    """Run the pending runs, ``jobs_per_gpu`` at a time on each GPU. Returns the number of failures.

    Every run is its own process, pinned to one GPU through ``CUDA_VISIBLE_DEVICES``.
    Its output goes to ``train.log`` in the run directory.
    """
    todo: queue.Queue[PlannedRun] = queue.Queue()
    for run in runs:
        if skip_completed and run.status == "completed":
            continue
        run.status = "queued"
        todo.put(run)
    lock = threading.Lock()
    total, done = todo.qsize(), [0]
    write_manifest(manifest_path, experiment, runs)

    def worker(gpu: str) -> None:
        while True:
            try:
                run = todo.get_nowait()
            except queue.Empty:
                return
            environment = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": gpu,
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                # The machine is shared: keep each run to a couple of CPU threads.
                "OMP_NUM_THREADS": str(cpu_threads),
                "OPENBLAS_NUM_THREADS": str(cpu_threads),
                "MKL_NUM_THREADS": str(cpu_threads),
            }
            Path(run.output).mkdir(parents=True, exist_ok=True)
            started = time.time()
            with lock:
                run.status = "running"
                write_manifest(manifest_path, experiment, runs)
                print(f"[start  gpu {gpu}] {run.label}", flush=True)
            command = run.command + (["--resume"] if resume else [])
            with open(Path(run.output) / "train.log", "a") as log:
                code = subprocess.call(
                    command, env=environment, stdout=log, stderr=subprocess.STDOUT
                )
            with lock:
                run.status = run_status(run.output) if code == 0 else "failed"
                done[0] += 1
                write_manifest(manifest_path, experiment, runs)
                print(
                    f"[{run.status:<9} {done[0]}/{total}] {run.label} "
                    f"({time.time() - started:.0f} s, exit {code})",
                    flush=True,
                )

    threads = [
        threading.Thread(target=worker, args=(gpu,), daemon=True)
        for gpu in gpus
        for _ in range(jobs_per_gpu)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sum(run.status == "failed" for run in runs)


# Columns of the run summary: header -> (where to find it, key, digits).
SUMMARY_COLUMNS = {
    "α RMSE": ("metrics", "reconstruction/posterior_mean/alpha_rmse", 4),
    "Bayes α RMSE": ("oracle", "bayes_alpha_rmse", 4),
    "oracle gap (RMS)": ("metrics", "reconstruction/posterior_mean/oracle_gap_mse", 4),
    "low-S/N α RMSE": ("metrics", "reconstruction/alpha_rmse_low_snr", 4),
    "flux RMSE": ("metrics", "reconstruction/posterior_mean/flux_rmse", 4),
    "post. disp.": ("metrics", "population/posterior/dispersion_ratio", 3),
    "post. disp. low S/N": ("metrics", "population/posterior_low_snr/dispersion_ratio", 3),
    "post. W1": ("metrics", "population/posterior/alpha_w1", 4),
    "post. manifold": ("metrics", "population/posterior/manifold_rmse", 4),
    "coverage 90%": ("metrics", "calibration/coverage_90", 3),
    "std / exact": ("metrics", "calibration/posterior_std_ratio", 2),
    "prior disp.": ("metrics", "population/prior/dispersion_ratio", 3),
    "prior W1": ("metrics", "population/prior/alpha_w1", 4),
    "prior outside": ("metrics", "population/prior/out_of_range_fraction", 3),
    "response gain": ("metrics", "sensitivity/ensemble/response_gain", 2),
    "IVAR log RMSE": ("metrics", "joint/ivar_log_rmse", 3),
    "KL total": ("latent", "kl_total", 2),
    "min latent std": ("metrics", "latent/posterior_std_min", 4),
}


def summarize_runs(runs: list[PlannedRun], split: str = "validation") -> list[dict]:
    """One row of headline validation metrics per finished run."""
    rows = []
    for run in runs:
        row = {"run": run.label, "status": run_status(run.output)}
        path = Path(run.output) / "metrics" / f"{split}_final.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            metrics = saved["metrics"]
            sources = {
                "metrics": metrics,
                "oracle": saved["oracle"],
                "latent": {
                    "kl_total": sum(
                        v for k, v in metrics.items() if k.startswith("latent/kl_per_dimension_")
                    )
                },
            }
            row["epochs"] = saved["details"].get("training", {}).get("epochs", "")
            for header, (source, key, digits) in SUMMARY_COLUMNS.items():
                value = sources[source].get(key)
                if value is None:
                    row[header] = ""
                elif header == "oracle gap (RMS)":
                    row[header] = f"{value**0.5:.{digits}f}"
                else:
                    row[header] = f"{value:.{digits}f}"
            row["late drift"] = _late_drift(Path(run.output))
        rows.append(row)
    return rows


def _late_drift(run_dir: Path, window: int = 10) -> str:
    """Relative change of the validation alpha RMSE between the last two windows of epochs.

    A convergence check: close to zero when training has levelled off, clearly negative
    when the error is still falling at the end of the budget.
    """
    import csv

    path = run_dir / "metrics" / "validation_history.csv"
    if not path.is_file():
        return ""
    with open(path, newline="") as f:
        values = [
            float(row["val/reconstruction/posterior_mean/alpha_rmse"]) for row in csv.DictReader(f)
        ]
    if len(values) < 2 * window:
        return ""
    last = sum(values[-window:]) / window
    before = sum(values[-2 * window : -window]) / window
    return f"{100 * (last / before - 1):+.1f}%"
