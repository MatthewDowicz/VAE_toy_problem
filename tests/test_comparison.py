from __future__ import annotations

import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

from ivar_vae import comparison, metrics
from ivar_vae.config import EvaluationConfig
from ivar_vae.evaluation import EvaluationResult
from ivar_vae.training import run_training
from test_training import tiny_run

MODELS = ("flux_only", "loss_ivar")
SEEDS = (42, 43)


@pytest.fixture(scope="module", autouse=True)
def headless_backend():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def runs_dir(tiny, tmp_path_factory):
    """Two models x two seeds, trained for one epoch, in the layout the ablation uses."""
    root = tmp_path_factory.mktemp("runs")
    for model in MODELS:
        for seed in SEEDS:
            run = tiny_run(tiny, root / "regional_snr" / model / f"seed{seed}", model, epochs=1)
            run_training(replace(run, seed=seed), verbose=False)
    return root


@pytest.fixture(scope="module")
def gathered(runs_dir):
    return comparison.gather(runs_dir, "regional_snr", list(SEEDS), "val")


def test_gather_finds_every_run(gathered, runs_dir):
    runs, context, missing = gathered
    assert list(runs) == list(MODELS) and all(len(results) == 2 for results in runs.values())
    assert context == {
        "dataset_name": "regional_snr",
        "split": "validation",
        "n_spectra": 400,
        "seeds": [42, 43],
    }
    assert len(missing) == 4 * 2  # the four models that were not trained here
    _, _, missing_seed = comparison.gather(runs_dir, "regional_snr", [42, 43, 44], "val")
    assert len(missing_seed) == 4 * 3 + 2
    selected, _, missing = comparison.gather(runs_dir, "regional_snr", SEEDS, models=MODELS)
    assert list(selected) == list(MODELS) and not missing
    with pytest.raises(FileNotFoundError):
        comparison.gather(runs_dir, "variable_snr", [42], "val")


def test_cell_reports_the_sample_standard_deviation():
    # ddof = 1: the spread of (0.1, 0.2, 0.3) is 0.1, not the population value 0.0816.
    assert comparison._cell(np.array([0.1, 0.2, 0.3])) == "0.2000 ± 0.1000"
    assert comparison._cell(np.array([1.0, 3.0]), 2) == f"2.00 ± {np.sqrt(2):.2f}"
    # A spread below the last printed digit is not rounded to zero.
    assert comparison._cell(np.array([0.04100, 0.04102, 0.04098])) == "0.0410 ± 0.00002"
    assert comparison._cell(np.array([0.5, 0.5 + 3e-7, 0.5 - 3e-7]), 3) == "0.500 ± 0.0000003"
    # Exactly zero spread, a single seed, missing seeds and nothing at all.
    assert comparison._cell(np.zeros(3), 3) == "0.000 ± 0.000"
    assert comparison._cell(np.array([0.25])) == "0.2500"
    assert comparison._cell(np.array([0.25, np.nan])) == "0.2500"
    assert comparison._cell(np.array([np.nan, np.nan])) == "n/a"


def test_tables(gathered, tiny):
    runs = gathered[0]
    tables, details = comparison.build_tables(runs, EvaluationConfig.from_yaml(tiny.eval_config))
    assert {"table1_reconstruction", "table2_reconstruction_by_snr", "table3a_population_posterior",
            "table3b_population_prior", "table4_ivar_utilization", "table5_pairwise_ablation"} <= set(tables)  # fmt: skip
    reconstruction = tables["table1_reconstruction"]
    assert [row["model"] for row in reconstruction] == [
        "Bayesian oracle",
        "A — Flux only",
        "B — IVAR loss",
    ]
    assert reconstruction[0]["oracle gap (MSE) ↓"] == "0" and "±" in reconstruction[1]["α RMSE ↓"]
    # The table entry is the mean and spread of the per-seed metric.
    values = [r.metrics["reconstruction/posterior_mean/alpha_rmse"] for r in runs["flux_only"]]
    assert reconstruction[1]["α RMSE ↓"] == comparison._cell(np.array(values))
    # Flux-only models cannot respond to IVAR.
    sensitivity = {row["model"]: row for row in tables["table4_ivar_utilization"]}
    assert sensitivity["A — Flux only"]["response amplitude"] == "0.000 ± 0.000"
    assert sensitivity["Bayesian oracle"]["ensemble response gain → 1"] == "1"
    assert "| model |" in comparison.to_markdown(reconstruction)
    assert list(tables)[:2] == [
        "table1_reconstruction",
        "table2_reconstruction_by_snr",
    ]  # in reading order
    calibration = tables["supporting_calibration_by_snr"]
    assert (
        calibration[0]["model"] == "Exact posterior"
        and calibration[0]["std / exact, low S/N"] == "1"
    )
    assert set(calibration[1]) == set(calibration[0])

    pairwise = tables["table5_pairwise_ablation"]
    assert [row["comparison"] for row in pairwise] == ["A → B"]
    # The same step against seed-to-seed variability, placed right after Table 5.
    seed_level = tables["supporting_seed_level_ablation"]
    assert [row["comparison"] for row in seed_level] == ["A → B"]
    assert list(tables).index("supporting_seed_level_ablation") == (
        list(tables).index("table5_pairwise_ablation") + 1
    )
    per_seed = {
        m: [r.metrics["reconstruction/posterior_mean/alpha_rmse"] for r in runs[m]] for m in MODELS
    }
    change = np.mean(per_seed["loss_ivar"]) - np.mean(per_seed["flux_only"])
    assert seed_level[0]["Δ α RMSE (Welch p)"].startswith(f"{change:+.4f} (")
    interval = details["A → B"]["reconstruction_mse"]
    assert interval["lo"] <= interval["mean"] <= interval["hi"]
    # New minus old, with each observation's squared error averaged over seeds.
    truth = runs["flux_only"][0].predictions["alpha_true"]
    error = {
        m: np.mean([(r.predictions["alpha_posterior_mean"] - truth) ** 2 for r in runs[m]], axis=0)
        for m in MODELS
    }
    assert interval["mean"] == pytest.approx(np.mean(error["loss_ivar"] - error["flux_only"]))
    # A and B are both flat in the sensitivity test, so their response errors are identical.
    assert details["A → B"]["ensemble_response_mse"]["mean"] == pytest.approx(0.0, abs=1e-12)


def _results(key, values):
    return [EvaluationResult({key: value}, {}, {}, {}, {}) for value in values]


def test_seed_level_ablation_tests_each_step_against_seed_variability():
    key = "reconstruction/posterior_mean/alpha_rmse"
    runs = {
        "flux_only": _results(key, [0.30, 0.32, 0.31]),
        "loss_ivar": _results(key, [0.10, 0.12, 0.11]),
        "input_ivar": _results(key, [0.09, 0.11, 0.10]),
        "weighted_input": _results(key, [0.08, 0.08, 0.08]),
    }
    rows = {row["comparison"]: row for row in comparison.seed_level_ablation(runs)}
    assert list(rows) == ["A → B", "B → C", "C → D"]  # a step needs both of its models
    ranges, change = "α RMSE: range over seeds, old → new", "Δ α RMSE (Welch p)"
    assert rows["A → B"][ranges] == "0.3000–0.3200 → 0.1000–0.1200"
    # New minus old; a difference of 25 standard errors.
    assert rows["A → B"][change] == "-0.2000 (<0.001)"
    # Equal variances and sizes: the test has 2 (n - 1) degrees of freedom.
    standard_error = np.sqrt(2 * 1e-4 / 3)
    p = 2 * stats.t.sf(0.01 / standard_error, df=4)
    assert rows["B → C"][change] == f"-0.0100 ({p:.3f})" and 0.2 < p < 0.4
    # A model without any spread is tested with the other model's spread alone.
    p = 2 * stats.t.sf(0.02 / np.sqrt(1e-4 / 3), df=2)
    assert rows["C → D"][change] == f"-0.0200 ({p:.3f})"
    # It agrees with SciPy's implementation.
    a, b = np.array([0.30, 0.32, 0.31]), np.array([0.29, 0.335, 0.30])
    expected = stats.ttest_ind(b, a, equal_var=False).pvalue
    assert comparison._welch_p(a, b) == f"{expected:.3f}"
    # Metrics a run does not have are left out rather than reported as missing numbers.
    assert set(rows["A → B"]) == {"comparison", ranges, change}
    # Two models that are constant over seeds cannot be tested; nor can single seeds.
    constant = {"flux_only": _results(key, [0.2, 0.2]), "loss_ivar": _results(key, [0.1, 0.1])}
    assert comparison.seed_level_ablation(constant)[0][change] == "-0.1000 (n/a)"
    assert comparison._welch_p(np.array([0.2]), np.array([0.1, 0.3])) == "n/a"


def test_fast_w1_matches_the_reference_metric():
    sample = np.random.default_rng(0).uniform(-0.1, 1.1, size=777)
    assert comparison._fast_w1(sample, (0.0, 1.0)) == pytest.approx(
        metrics.alpha_w1(sample), rel=1e-10
    )


def test_write_comparison(gathered, tiny, tmp_path):
    runs, context, _ = gathered
    eval_config = EvaluationConfig.from_yaml(tiny.eval_config)
    comparison.write_comparison(
        {"regional_snr": runs}, {"regional_snr": context}, eval_config, tmp_path, "png"
    )
    names = {path.name for path in tmp_path.iterdir()}
    for figure in ("01_reconstruction_examples", "02_alpha_recovery", "03_error_vs_snr", "04_alpha_population",
                   "05_joint_line_fluxes", "06_ivar_sensitivity"):  # fmt: skip
        assert f"{figure}.png" in names
        assert (tmp_path / f"{figure}.png").stat().st_size > 20_000
    assert {
        "tables.md",
        "summary.json",
        "table1_reconstruction.csv",
        "table5_pairwise_ablation.csv",
    } <= names
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["datasets"]["regional_snr"]["context"]["seeds"] == [42, 43]
    assert len(summary["datasets"]["regional_snr"]["per_seed"]["flux_only"]) == 2
    assert "Table 5 — Pairwise ablation" in (tmp_path / "tables.md").read_text()

    # Two datasets side by side: per-dataset files are prefixed and one combined S/N figure is written.
    combined = tmp_path / "combined"
    comparison.write_comparison(
        {"regional_snr": runs, "variable_snr": runs},
        {"regional_snr": context, "variable_snr": {**context, "dataset_name": "variable_snr"}},
        eval_config, combined, "png",
    )  # fmt: skip
    names = {path.name for path in combined.iterdir()}
    assert {
        "03_error_vs_snr.png",
        "regional_snr_02_alpha_recovery.png",
        "variable_snr_table1_reconstruction.csv",
    } <= names


def test_summarize_runs(runs_dir):
    from ivar_vae.experiments import PlannedRun, summarize_runs

    done = PlannedRun(
        "x",
        "g",
        "regional_snr",
        "flux_only",
        42,
        str(runs_dir / "regional_snr" / "flux_only" / "seed42"),
    )
    absent = PlannedRun("x", "g", "regional_snr", "joint_ivar", 42, str(runs_dir / "nowhere"))
    rows = summarize_runs([done, absent])
    assert rows[0]["status"] == "completed" and rows[0]["epochs"] == 1
    assert float(rows[0]["α RMSE"]) > 0 and float(rows[0]["Bayes α RMSE"]) > 0
    assert rows[0]["IVAR log RMSE"] == ""  # only the joint model reconstructs IVAR
    assert rows[1] == {"run": "regional_snr/joint_ivar/seed42", "status": "pending"}
