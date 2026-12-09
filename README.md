# ivar-vae

A controlled toy experiment on how inverse-variance (IVAR) information should enter a
variational autoencoder for noisy spectra: at the encoder input, in the reconstruction
loss, or both.

Each spectrum is a flat continuum with two Gaussian emission lines whose flux ratio is
set by one parameter, `alpha ~ U(0, 1)`. Noise is Gaussian with known per-pixel IVAR.
Because the model is linear in `alpha`, the maximum-likelihood estimate and the exact
posterior are closed-form, so every VAE can be compared with the best possible answer.

Three levels are kept apart throughout:

1. **Intrinsic truth** (`flux_true`, `alpha`): what the noiseless population looks like.
   Used for evaluation only.
2. **Analytical benchmark**: the MLE, the Bayesian posterior mean and the exact
   posterior. What the observations allow at best.
3. **Learned InfoVAE**: an encoder and decoder that must learn the spectral family and
   the inference from noisy training spectra alone.

## Status

The primary A–E ablation and the wavelength-dependent Model F extension have completed validation.

- the statistical problem is validated ([00_data_and_benchmark_investigation.ipynb](00_data_and_benchmark_investigation.ipynb));
- the five models, training, evaluation, tracking and comparison are implemented and tested;
- the controls, the two pilots and the 30-run ablation (5 models x 2 noise regimes x 3
  seeds, 100 epochs) have been trained and evaluated on the **validation** split
  ([01_vae_ablation_results.ipynb](01_vae_ablation_results.ipynb));
- Model F has a validation pilot and three 100-epoch runs per backend on the wavelength-dependent
  dataset. The focused notebook compares the CUDA runs of D, E, and F and reports the flux
  recovery diagnostics. [02_specific_vae_ablation_results.ipynb](02_specific_vae_ablation_results.ipynb#Model-F-on-GPU)
- the **test split has not been evaluated**. It is one command away (see below) and is
  held back until the protocol is declared frozen.

### Results in brief (validation split, three seeds)

alpha RMSE of the posterior-mean estimate, as mean ± sample standard deviation over seeds:

| | Wavelength-dependent noise | Spectrum-dependent noise |
|---|---|---|
| Bayesian oracle | 0.0399 | 0.0646 |
| Unconstrained MLE | 0.0446 | 0.0752 |
| A - Flux only | 0.0841 ± 0.0032 | 0.0856 ± 0.0021 |
| B - IVAR loss | 0.0428 ± 0.0002 | 0.0659 ± 0.0002 |
| C - Input IVAR | 0.0425 ± 0.0007 | 0.0659 ± 0.0003 |
| D - Weighted input | 0.0410 ± 0.00005 | 0.0658 ± 0.0004 |
| E - Joint IVAR | 0.0416 ± 0.0003 | 0.0665 ± 0.0009 |

The p-values below are from Welch's t-test across the three training seeds.

- **A→B, weighting the loss, is the decisive step** (p = 0.002). With plain MSE the fit
  is dominated by the noisiest spectra and the model reproduces noise. Even at its best
  regularization Model A reaches only 0.070, about the level of unweighted least squares
  (0.075).
- **B→C, IVAR at the encoder input, does not detectably improve accuracy here**
  (p = 0.46), because the noise level can be read from the flux. It is what lets a model
  respond to IVAR at all.
- **C→D, the weighted-flux representation, is better** under wavelength-dependent noise,
  in every seed: three times more accurate in its response to IVAR (p < 0.001), 2.7 times
  closer to the Bayesian posterior mean in mean square (p = 0.03), better prior samples.
  The gain in alpha RMSE itself is small (4%, p = 0.06). Under spectrum-dependent noise
  the two tie.
- **D→E, reconstructing IVAR, does not help** the intrinsic spectrum: slightly worse under
  wavelength-dependent noise (p = 0.06), no detectable difference under spectrum-dependent
  noise.
- Decoded posterior samples of every IVAR-weighted model recover the uniform population
  (dispersion ratio 0.99-1.00).
- The KL coefficient has a principled value, `2 / (N_pixels * mean IVAR)`, at which the
  learned posterior width matches the exact one.

With three seeds, only the A→B step and the differences in IVAR response are beyond
doubt. The notebook has the full tables, figures, uncertainties and the limits of these
results. Figures are in `reports/figures/vae/`, tables in
`reports/results/model_comparison/`.

## The models

| ID | Name | Encoder input | Decoder output | Reconstruction loss |
|---|---|---|---|---|
| A | `flux_only` | `x` | flux | MSE |
| B | `loss_ivar` | `x` | flux | normalized chi-squared |
| C | `input_ivar` | `(x, w~)` | flux | normalized chi-squared |
| D | `weighted_input` | `(x w~, w~)` | flux | normalized chi-squared |
| E | `joint_ivar` | `(x w~, w~)` | flux and log IVAR | normalized chi-squared + `gamma` x log-IVAR loss |
| F | `weighted_output` | `(x w~, w~)` | weighted continuum-subtracted flux and normalized IVAR | weighted-flux MSE + `gamma` × normalized-IVAR MSE |

`x = F_obs - 1` is the continuum-subtracted flux and `w~ = w / mean_train_ivar` the IVAR
divided by its mean over the training split. Each step changes one decision: A→B weights
the loss, B→C shows IVAR to the encoder, C→D changes how it is presented, D→E makes the
decoder reconstruct it. F reconstructs both input channels directly. All models share
the hidden layers (128, 64, 32, mirrored in the decoder), a 4-dimensional latent,
Adam at 1e-3, batch 256 and 100 epochs. Parameter counts are 87,112 (A, B), 119,880
(C, D) and 152,904 (E, F).

The network is told nothing about the two-Gaussian family. The decoder predicts a free
flux vector; alpha is measured afterwards by projecting that vector onto the family.

### Model F on wavelength-dependent noise

With `y = (F_obs - 1) * w~`, F minimizes `MSE(y_hat, y) + gamma * MSE(w~_hat, w~)`
over the pixels and batch. Both targets come from the observation. The IVAR head
uses softplus with a tiny positive offset. Evaluation recovers physical flux as
`1 + y_hat / max(w~_hat, 0.001)` for each decoded spectrum, then averages the recovered
fluxes for the posterior-mean estimate. The denominator floor is below the minimum
normalized training IVAR of 0.00314. Training uses the two native output channels.

The centered training target variances were 0.0974 for weighted flux and 2.912 for
normalized IVAR, giving an initial channel weight of about 0.033. The validation pilot
used seed 42 for 12 epochs at `gamma = 0.01, 0.033, 0.1`. All three passed the normalized
IVAR RMSE threshold of 0.35 and yielded finite fluxes. Their validation alpha oracle-gap
MSEs were 0.04884, 0.02959, and 0.03574, respectively, so the full runs use `gamma = 0.033`.

The weighted-flux MSE and D's normalized chi-squared have the same expected noise
contribution when averaged over the training pixels, `1 / mean_train_ivar`. The runs
retain `beta_kl = 2.45e-5` and `lambda_mmd = 2.45e-4`. Over the last ten epochs of the CPU runs,
the average weighted-flux MSE, weighted IVAR term, weighted KL and weighted MMD were
`3.19e-3`, `3.41e-5`, `2.18e-4` and `2.04e-6`, respectively. The loss history provides
the realized balance under the common coefficients.

On CUDA, F gave validation alpha RMSE of **0.1816 ± 0.0253** and intrinsic flux RMSE
of **0.2135 ± 0.0191**. D scored 0.0410 and 0.0124, and E scored 0.0416 and 0.0131.
F also had poorer posterior and prior population recovery, line-flux conservation,
and IVAR response. Its log-IVAR RMSE was 0.4122 versus 0.0938 for E. Across F's decoded
prior draws, 1.67% of pixels used the denominator floor and the largest absolute flux
excursion from the continuum was about 745. All recorded recovered fluxes were finite.
The CUDA rerun used the previously selected weight of 0.033, seeds 42, 43, and 44, and
the same optimizer, 100-epoch budget, data splits, and evaluation settings as the
original comparison. [CUDA comparison tables](reports/results/model_comparison/weighted_output_gpu/tables.md)

The earlier CPU runs gave validation alpha RMSE of 0.1711 ± 0.0232 and intrinsic flux
RMSE of 0.2095 ± 0.0212. Their checkpoints and reports are available for the backend
comparison. [CPU Model F comparison tables](reports/results/model_comparison/weighted_output/tables.md)

## Layout

```
configs/
  base.yaml                 architecture, optimizer, regularization, logging, W&B
  evaluation.yaml           evaluation settings shared by the oracle and every model
  data/                     one YAML per noise regime
  model/                    one YAML per model (A–F)
  experiments/              smoke test, controls, pilots, primary ablation, Model A check
src/ivar_vae/
  config.py                 typed, validated configurations and their merging
  types.py                  Dataset, TrainBatch, EvalBatch, Normalization
  data.py                   spectral family, noise regimes, saved dataset directories
  analytical.py             weighted MLE and the exact truncated-normal posterior
  validation.py             numerical checks that must pass before training
  benchmarks.py             cached analytical references and sensitivity inputs
  representations.py        encoder inputs and decoder outputs
  models.py                 one configurable Equinox InfoVAE
  losses.py                 MSE, chi-squared, joint loss, KL, MMD
  training.py               compiled steps, the training loop, checkpoint evaluation
  evaluation.py             model inference and the three scientific tests
  metrics.py                every metric, in NumPy, shared by oracle and models
  comparison.py             cross-run tables, paired bootstrap, final figures
  experiments.py            experiment grids, manifests, the multi-GPU runner
  plotting.py               all figures; styles/scientific.mplstyle
  tracking.py               W&B and the record of the software environment
  checkpointing.py          models and resumable training state
scripts/                    thin command-line entry points (see below)
tests/                      one file per module
00_data_and_benchmark_investigation.ipynb   the statistical problem, before any network
01_vae_ablation_results.ipynb               controls, primary ablation and Model F
02_specific_vae_ablation_results.ipynb      wavelength-dependent ablation and Model F diagnostics
data/                       saved datasets (git-ignored)
benchmarks/                 analytical references per dataset and split
runs/                       one directory per training run (git-ignored)
reports/figures/            pre-training figures; vae/<regime>/ holds the comparison figures
reports/results/            data_validation/, pilots/ and model_comparison/<regime>/
```

## Running

The `flowqso` conda environment has everything needed (JAX with CUDA, Equinox, Optax,
W&B). Scripts find the package on their own; `pip install -e .` is optional.

```bash
# 1. Data, validation and analytical references (once)
for regime in clean constant_snr variable_snr regional_snr; do
    python scripts/generate_data.py --config configs/data/$regime.yaml --output data/$regime
    python scripts/validate_data.py --dataset data/$regime --output reports/results/data_validation/$regime
done
for regime in constant_snr variable_snr regional_snr; do
    python scripts/build_benchmarks.py --dataset data/$regime --split val --output benchmarks/$regime/val
done

# 2. Tests (they run on the CPU and never touch the GPUs)
pytest

# 3. One model
python scripts/train.py --model configs/model/weighted_input.yaml --dataset data/regional_snr \
    --benchmarks benchmarks/regional_snr/val --seed 42 --group regional-snr-v1

# 4. A whole experiment, spread over the GPUs
python scripts/run_ablation.py --config configs/experiments/primary_ablation.yaml --dry-run
python scripts/run_ablation.py --config configs/experiments/primary_ablation.yaml --skip-completed
python scripts/summarize_runs.py --config configs/experiments/primary_ablation.yaml

# 5. Original A–E comparison, from the saved evaluations
python scripts/compare_runs.py --dataset all --split val --models flux_only loss_ivar input_ivar weighted_input joint_ivar \
    --output reports/results/model_comparison/combined --figures-dir reports/figures/vae/combined

# 6. Model F pilot, full runs and D/E/F validation comparison
python scripts/run_ablation.py --config configs/experiments/weighted_output_pilot.yaml --skip-completed --wandb-mode disabled
python scripts/run_ablation.py --config configs/experiments/weighted_output_extension.yaml --skip-completed --wandb-mode disabled
python scripts/compare_runs.py --dataset regional_snr --split val --models weighted_input joint_ivar weighted_output \
    --output reports/results/model_comparison/weighted_output --figures-dir reports/figures/vae/weighted_output

# 7. Model F CUDA rerun with the frozen loss weight
JAX_PLATFORMS=cuda python scripts/run_ablation.py --config configs/experiments/weighted_output_gpu.yaml \
    --gpus 0,1 --jobs-per-gpu 2 --skip-completed --resume --wandb-mode disabled
```

The experiments, in the order they were run:

| File in `configs/experiments/` | Runs | Purpose |
|---|---|---|
| `smoke_test.yaml` | 5 | 100 steps of each primary model |
| `clean_control.yaml` | 1 | Model A on noiseless spectra: can the network learn the family at all? |
| `constant_control.yaml` | 2 | Models A and B on constant IVAR: they must coincide |
| `regularization_pilot.yaml` | 8 | KL and MMD strength, on Model D and on the noiseless control |
| `joint_loss_pilot.yaml` | 3 | weight of the IVAR term in Model E |
| `primary_ablation.yaml` | 30 | five models x two noise regimes x three seeds |
| `model_a_regularization_check.yaml` | 6 | supplementary: Model A at stronger regularization |
| `weighted_output_pilot.yaml` | 3 | Model F's IVAR loss weight on wavelength-dependent validation data |
| `weighted_output_extension.yaml` | 3 | Model F on wavelength-dependent noise at seeds 42, 43, and 44 |
| `weighted_output_gpu.yaml` | 3 | Model F CUDA rerun at the same seeds, saved under `runs/gpu/` |

Each pilot config states its validation selection rule. The selected values are in
`configs/base.yaml` (`beta_kl`, `lambda_mmd`) and the model configs for E and F (`gamma_ivar`).

`run_ablation.py` runs each configuration as its own `train.py` process, pinned to one
GPU, three at a time per GPU by default (`--gpus 0,1 --jobs-per-gpu 3`). It writes a
manifest under `runs/manifests/` with every run's model, dataset, seed, output directory,
overrides, exact command and status, so single runs can also be submitted to a batch
system. `--resume` continues interrupted runs from their last checkpoint.

### The held-out test split

The test split has been generated and saved but **never evaluated**: no benchmark has
been built for it and no model has seen it. It is for the final comparison, once the
models, hyperparameters, training budget and evaluation definitions are frozen:

```bash
for regime in variable_snr regional_snr; do
    python scripts/build_benchmarks.py --dataset data/$regime --split test --output benchmarks/$regime/test
    for model in flux_only loss_ivar input_ivar weighted_input joint_ivar; do
        for seed in 42 43 44; do
            python scripts/evaluate.py --run-dir runs/$regime/$model/seed$seed \
                --benchmarks benchmarks/$regime/test --split test --checkpoint final
        done
    done
done
python scripts/compare_runs.py --dataset all --split test --models flux_only loss_ivar input_ivar weighted_input joint_ivar \
    --output reports/results/model_comparison/test --figures-dir reports/figures/vae/test
```

The checkpoint convention is fixed in advance: the final checkpoint after the common
training budget, for every model and every metric. The CUDA Model F final checkpoints
are under `runs/gpu/regional_snr/weighted_output/`.

## What a run writes

```
runs/regional_snr/weighted_input/seed42/
  config.yaml              the fully resolved configuration, data checksums included
  normalization.json       mean training IVAR and continuum
  metadata.json            status, timings, package versions, source checksum, GPU
  wandb_run_id.txt
  train.log
  checkpoints/             epoch0010.eqx ... final.eqx, training_state.eqx (for resuming)
  metrics/                 training_history.csv, validation_history.csv, validation_final.json
  predictions/             validation.npz (per spectrum), sensitivity_validation.npz
  figures/                 the six per-run figures as PDF
```

`predictions/validation.npz` holds, for every validation spectrum, the truth, the
analytical estimates, the model's point estimates, posterior samples and posterior width,
its spectral and manifold errors, its line fluxes and its latent parameters, together
with the decoded prior samples. Every table and comparison figure is built from these
files without running a model again.

## Conventions that fix the meaning of the numbers

**Objective.** `L = L_rec + beta_kl * KL + lambda_mmd * MMD`.

- Reconstruction terms are means over pixels and over the batch.
- The chi-squared term is divided by the mean training IVAR, `mean_i (w_i / w_bar) r_i^2`.
  For constant IVAR this is exactly the MSE, which is what the A/B control tests.
- The KL divergence is summed over latent dimensions and averaged over the batch.
- The MMD uses `k(x, y) = exp(-|x - y|^2 / (2 * 2.0^2))` and the biased estimator, against
  fresh standard-normal samples of the batch size.
- Model E's flux term is weighted by the measured IVAR, never by the predicted one.
- The encoder's log-variance is clipped to [-20, 5] for numerical safety.

For comparison, the InfoVAE loss in `desisky` uses half the MSE, averages the KL over
latent dimensions, weights the MMD by about 4 and uses a kernel bandwidth of
`sqrt(2 / latent_dim)`. Coefficients do not carry over between the two without rescaling.

**Why beta_kl = 2.45e-5.** With `L_rec = mean_i (w_i / w_bar) r_i^2` the Gaussian
log-likelihood of a spectrum is `-(N_pixels * w_bar / 2) * L_rec`, so the objective is the
negative ELBO of the true noise model exactly when
`beta_kl = 2 / (N_pixels * w_bar) = 2 / (256 * 318.2) = 2.45e-5`. A larger value tempers
the likelihood and widens the learned posterior by `sqrt(beta_kl / 2.45e-5)`; a smaller
one narrows it. The pilot confirmed this to within 5% from 0.4 to 4 times this value (see
the results notebook). For Model A the MSE corresponds to assuming unit noise variance in
every pixel, so no single coefficient matches it to the true, heteroscedastic noise.

**Random numbers.** Independent streams, each derived from one seed:

| Seed | Streams |
|---|---|
| `data_seed` (data configs) | alpha, noise levels, unit-normal noise, per split |
| training seed (`--seed`) | network initialization; minibatch order per epoch; latent noise and MMD prior samples per step |
| evaluation seed (`configs/evaluation.yaml`) | validation subset; exact-posterior draws; latent posterior and prior draws; sensitivity ensemble; bootstrap |

Training keys are functions of `(seed, stream, step or epoch)`, so models with the same
seed share initialization where their shapes agree, minibatch order and latent noise, and
a resumed run continues exactly. Evaluation draws depend only on the evaluation seed, so
every model and every checkpoint is scored on identical noise.

**Evaluation.**

- alpha of a decoded spectrum is its unweighted projection onto the family,
  `d . (F - b) / d . d`, never clipped to [0, 1].
- The point estimate compared with the Bayesian posterior mean is the average of decoded
  posterior draws (64 during training, 256 for the final evaluation), not the decoder at
  the encoder mean.
- Population comparisons use one decoded posterior draw per spectrum, repeated 5 times.
- Line fluxes are integrated over the two halves of the spectrum and divided by the fixed
  theoretical total, never by their own sum.
- RMSE against S/N uses the ten logarithmic bins of the pre-training figures; low,
  medium and high S/N mean effective S/N below 3, 3 to 10, and 10 or more.
- The IVAR-sensitivity test holds the flux fixed and changes only IVAR, in three ways:
  the smooth conflicting-line profile (ratio swept at fixed total 26), an ensemble of 256
  real noisy spectra (ratio changed by 0.5 to 2 at fixed total), and the same spectra with
  all IVAR scaled by 0.5 to 2. The same latent noise is used at every IVAR setting.

## Tracking

Runs are logged to the W&B project `mdowicz/ivar-vae`, grouped by experiment phase
(`data-validation`, `analytical-benchmarks`, `clean-control`, `constant-ivar-control`,
`regularization-pilot`, `joint-loss-pilot`, `variable-snr-v1`, `regional-snr-v1`,
`model-a-regularization-check`, and `final-evaluation-v1` once the test split is
evaluated), with run names such as `D-weighted-input-z4-seed42`. Training metrics are
averaged over 100 steps; the three tests run on a fixed 2,000-spectrum validation subset
every epoch; the six figures are logged every 10 epochs. Use `--wandb-mode offline` on a
machine without network access and `wandb sync --sync-all` afterwards, or
`--wandb-mode disabled`. Everything is also written locally.

Runs of one pilot differ only in a hyperparameter, so their W&B names were given a
suffix by hand afterwards (`-regional-snr-r0.245`, `-gamma0.0003`). The controls were
first run at the pilot's reference regularization; those three runs are kept, named
`...-r1-superseded` and tagged `superseded`, and their directories are under
`runs/controls_reference_regularization/`.

## Figure conventions

- **Pre-training figures**: colour follows the quantity. Ink for intrinsic truth and
  theory, gray for observed flux and population histograms, blue for the unconstrained
  MLE, purple for the constrained MLE, orange for the Bayesian posterior mean, aqua for
  the exact posterior and its samples.
- **VAE figures**: colour identifies the model (A blue, B orange, C aqua, D purple,
  E olive, F teal, each with its own marker). Analytical references are drawn in ink and gray:
  truth solid, Bayesian oracle dashed.
- Every dataset figure names what it is drawn from (model, noise regime, split, number
  of spectra, seed) in the caption line above its panels.

## Differences from the written plan

- **Data configs** keep their existing flat format, and the datasets are the ones behind
  the pre-training figures. `version: v1` was added.
- **Line windows and S/N bins** are the existing definitions (the two halves of the
  spectrum; ten logarithmic bins), as the plan asks when they differ from its defaults.
- **Analytical functions** keep their existing names: `mle_alpha`, `constrained_mle`,
  `effective_snr`, and `posterior(...)`, which returns an object with `mean`, `var`,
  `sample`, `cdf`. Posterior moments use a stable quadrature, because SciPy's truncated
  normal returns negative variances when the MLE lies far outside the prior range.
- **Evaluation settings** live only in `configs/evaluation.yaml`; `base.yaml` has no
  duplicate `evaluation` block.
- **A whole epoch is one compiled scan** over the training step, rather than a Python
  loop of compiled steps; a test checks the two are the same computation.
- **`validate_data.py`** writes the numerical report; the pre-training figures stay in
  `make_initial_figures.py`.
- **No `uv.lock`**: `uv` is not installed here, and the environment is the `flowqso`
  conda environment. Package versions are recorded with every run.
- **No git commit is recorded** with the runs, because the repository has no commits yet;
  a checksum of the source and configs is recorded instead.
- **W&B artifacts** (checkpoints, predictions) are not uploaded; they stay in `runs/`.
  Latent diagnostics are logged as `val/latent/...` rather than `latent/...`, and the W&B
  workspace sections have to be arranged by hand in the web interface.
- **The regularization pilot has a fourth point**, r = 0.245, the ELBO-matched value,
  which is the one that was selected.
- **One supplementary experiment** was added: Model A alone at stronger regularization,
  to check that its deficit is not an artefact of the shared setting.
- **Three supporting tables** come with Tables 1-5: posterior calibration by S/N, latent
  usage, and each ablation step tested against the variation between training seeds.
  Table 5's bootstrap intervals hold the trained networks fixed, so the last of these is
  the one that says whether a difference would survive retraining.
- **The test split is not evaluated yet.**
- **Notebooks** are `00_...` and `01_...` at the repository root rather than six files
  under `notebooks/`.

## Reproducibility

Every split draws `alpha`, the noise levels and the unit-normal noise from separate
generators keyed on `(data_seed, split, stream)`. A split does not change when another
split is resized, and all four regimes share the same `alpha` values and unit-normal
draws, so they differ only in the IVAR applied. Saved splits carry a checksum that is
verified on loading, and a benchmark refuses to load against data it was not built from.

`flux_true` and `alpha` never enter a training objective: a training step receives a
`TrainBatch`, which has no field for them.
