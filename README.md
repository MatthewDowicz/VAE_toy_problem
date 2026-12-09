# ivar-vae

**How should known measurement noise be given to a variational autoencoder?**

Spectra come with a noise estimate for every pixel, usually stored as the inverse
variance (IVAR, `w = 1 / sigma^2`). A VAE trained on such data is meant to learn the
noise-free population behind the observations, and IVAR could enter it in several
places: the reconstruction loss, the encoder input, or the decoder output.

This repository tests those choices one at a time, on a toy problem simple enough that
the best possible answer is known exactly. Each choice can then be judged against that
answer, and not only against the other models.

## Summary

1. **Weight the reconstruction loss by IVAR.** This is the step that matters most.
   With a plain mean-squared error the noisiest spectra dominate the fit and the model
   reproduces noise.
2. **Give the encoder `(flux x IVAR, IVAR)` rather than `(flux, IVAR)`.** The gain in
   accuracy is small, but when the noise varies with wavelength this is the model whose
   answer changes with IVAR the way the exact posterior does.
3. **Do not ask the decoder to reconstruct IVAR.** Predicting IVAR alongside the flux
   did not help, and reconstructing the IVAR-weighted flux directly was far worse.

The best model is therefore **Model D** below: IVAR-weighted flux and IVAR into the
encoder, flux out of the decoder, an IVAR-weighted loss. On the central test case
(noise that varies with wavelength), its error in recovering the one free parameter of
a spectrum is 0.0410, against 0.0399 for the best possible estimate and 0.0841 for a VAE
that ignores IVAR.

These results are from the validation split, with three training seeds per model, on a
deliberately easy problem. [Results](#results) has the numbers and their limits.

## The toy problem

Each spectrum has 256 pixels on a wavelength axis from 0 to 1. It is a flat continuum
plus two Gaussian emission lines (centred at 0.30 and 0.70, standard deviation 0.025)
that share a fixed amount of flux:

```
F_true(lambda; alpha) = 1 + alpha * G1(lambda) + (1 - alpha) * G2(lambda)
alpha ~ Uniform(0, 1)
```

`alpha` is the only thing that differs between spectra: it sets how the flux is split
between the two lines. An observation adds independent Gaussian noise whose IVAR `w` is
known for every pixel:

```
F_obs = F_true + eps / sqrt(w),    eps ~ Normal(0, 1)
```

Four datasets differ only in the noise. S/N is the continuum divided by the noise
standard deviation.

| Dataset | Called in the results | Noise | Purpose |
|---|---|---|---|
| `clean` | noiseless control | none | can the network learn the family of spectra at all? |
| `constant_snr` | constant-IVAR control | S/N = 10 in every pixel of every spectrum | the weighted and unweighted losses must give the same model |
| `variable_snr` | spectrum-dependent noise | one S/N per spectrum, log-uniform between 1 and 50 | noise differs between spectra |
| `regional_snr` | wavelength-dependent noise | each half of a spectrum (one line each) has its own S/N, log-uniform between 1 and 50 | **the central case**: noise differs within a spectrum |

Each dataset has 50,000 training, 10,000 validation and 10,000 test spectra. All four
use the same `alpha` values and the same unit-normal noise draws, so they differ only in
the IVAR applied.

### Why this problem: the best possible answer is known

The spectrum is linear in `alpha`, so with Gaussian noise of known IVAR everything can
be computed in closed form:

- the maximum-likelihood estimate of `alpha` is a weighted least-squares fit;
- with the uniform prior on `alpha`, the posterior is a truncated normal distribution.

The mean of that posterior has the smallest mean squared error any estimator can reach
from the observed data. It is called the **Bayesian oracle** below. No VAE can beat it;
the questions are how close each one gets and whether it uses IVAR in the same way.

Three levels are kept apart throughout:

| Level | What it is | Role |
|---|---|---|
| Intrinsic truth | the noiseless spectrum and its `alpha` | evaluation only; never enters a training objective |
| Analytical benchmark | maximum-likelihood estimate, exact posterior, Bayesian oracle | what the observations allow at best |
| Learned VAE | an encoder and a decoder | must learn the family of spectra and the inference from noisy training spectra alone |

## The models

All six are InfoVAEs with the same network. They differ only in where IVAR enters.
Below, `x = F_obs - 1` is the continuum-subtracted flux and `w~ = w / mean training IVAR`
is the IVAR divided by one constant, its mean over the training split.

| ID | Config name | Encoder input | Decoder output | Reconstruction loss | What it tests |
|---|---|---|---|---|---|
| A | `flux_only` | `x` | flux | mean squared error | baseline: IVAR is not used |
| B | `loss_ivar` | `x` | flux | IVAR-weighted chi-squared | IVAR in the loss only |
| C | `input_ivar` | `(x, w~)` | flux | IVAR-weighted chi-squared | the encoder also sees IVAR |
| D | `weighted_input` | `(x * w~, w~)` | flux | IVAR-weighted chi-squared | the same information, given as IVAR-weighted flux |
| E | `joint_ivar` | `(x * w~, w~)` | flux and log IVAR | chi-squared + `gamma` x log-IVAR error | the decoder also reconstructs IVAR |
| F | `weighted_output` | `(x * w~, w~)` | `x * w~` and `w~` | mean squared error on both channels | the decoder reconstructs exactly what the encoder was given |

A to E form a chain in which each model changes one decision of the one before it. F is
a variant of E and was run on wavelength-dependent noise only.

Two definitions are worth spelling out.

- **The IVAR-weighted loss** is `mean_i (w_i / w_bar) * r_i^2`, where `r_i` is the
  difference between predicted and observed flux in pixel `i` and `w_bar` is the mean
  training IVAR. A noisy pixel counts for little, a precise one for a lot. With constant
  IVAR it is exactly the mean squared error.
- **The weighted input `(x * w~, w~)`** holds the two quantities through which a Gaussian
  measurement enters the likelihood. A pixel that carries no information (`w = 0`)
  contributes zero to both channels, whatever its flux value.

Everything else is shared: fully connected hidden layers of 128, 64 and 32 units in the
encoder (mirrored in the decoder), SiLU activations, a 4-dimensional latent, Adam at
1e-3, batches of 256 and 100 epochs. Only the first encoder layer and the last decoder
layer change size with the model, which gives 87,112 parameters for A and B, 119,880 for
C and D, and 152,904 for E and F.

The network is told nothing about the two-line family. The decoder predicts a free flux
vector; `alpha` is measured afterwards by projecting that vector onto the family.

## How the models are judged

Each trained model is put through three tests, each with a known right answer.

1. **Reconstruction.** For every validation spectrum, average the decoded posterior
   draws and measure `alpha`. The error against the true `alpha` (alpha RMSE) is
   compared with the oracle's. The *gap to the oracle* is the mean squared difference
   between the model's `alpha` and the oracle's.
2. **Population.** Decoded samples should reproduce the intrinsic population,
   `alpha ~ Uniform(0, 1)`. This is checked for posterior draws (one per spectrum) and
   for draws from the prior.
3. **Response to IVAR.** Hold the flux fixed, change only the IVAR, and compare how the
   model's `alpha` moves with how the oracle's moves. A *response gain* of 1 is the
   correct response; 0 means the model ignores IVAR.

## Results

Validation split, 10,000 spectra per dataset. Model entries are the mean ± sample
standard deviation over three training seeds (42, 43, 44). The number is the alpha RMSE
of the posterior-mean estimate; lower is better.

| | Wavelength-dependent noise | Spectrum-dependent noise |
|---|---|---|
| Bayesian oracle (best possible) | 0.0399 | 0.0646 |
| Maximum likelihood (no prior on `alpha`) | 0.0446 | 0.0752 |
| A, flux only | 0.0841 ± 0.0032 | 0.0856 ± 0.0021 |
| B, IVAR in the loss | 0.0428 ± 0.0002 | 0.0659 ± 0.0002 |
| C, IVAR at the input | 0.0425 ± 0.0007 | 0.0659 ± 0.0003 |
| D, weighted input | 0.0410 ± 0.00005 | 0.0658 ± 0.0004 |
| E, also reconstructs IVAR | 0.0416 ± 0.0003 | 0.0665 ± 0.0009 |
| F, reconstructs both input channels | 0.1816 ± 0.0253 | not run |

### What each step did

The p-values are from Welch's t-test across the three training seeds. They ask whether a
difference would survive retraining, and with three seeds they are coarse. Where two
numbers are given, the first is for wavelength-dependent noise and the second for
spectrum-dependent noise.

- **A to B, weighting the loss, is the decisive step** (p = 0.002 and 0.003). Model A's
  posteriors are also far too narrow: its 90% intervals contain the truth 38% and 51% of
  the time. Stronger regularization improves A to 0.070 in both regimes (one seed), still
  short of B.
- **B to C, showing IVAR to the encoder, does not detectably improve accuracy**
  (p = 0.46 and 0.87). In this toy the noise level can largely be read from the scatter
  of the flux itself, which is the likely reason. What C gains is the ability to respond
  to IVAR at all: B never sees it, so its response gain is 0, while C's is 0.92 ± 0.05
  under wavelength-dependent noise.
- **C to D, the weighted-flux input, is better when noise varies with wavelength**, in
  every seed. D's gap to the oracle is 2.7 times smaller (p = 0.03), its error in the
  response to IVAR is 3 times smaller (p < 0.001, response gain 1.00 ± 0.02), and far
  fewer of its prior samples fall outside the allowed range of `alpha` (0.5% against
  4.5%). The gain in alpha RMSE itself is small: 4%, p = 0.06. Under spectrum-dependent
  noise the two tie.
- **D to E, reconstructing IVAR, does not help.** E does learn to predict IVAR, but its
  flux estimate is slightly worse under wavelength-dependent noise (p = 0.06) and not
  detectably different under spectrum-dependent noise (p = 0.31).
- **F is far worse on every measure.** Its intrinsic flux RMSE is 0.21 against 0.012 for
  D. F must recover flux by dividing one predicted channel by the other, and for prior
  samples that division is unstable: 1.67% of pixels hit the floor placed under the
  predicted IVAR, with excursions of up to 745 from a continuum of 1. An earlier set of
  CPU runs gave the same picture (alpha RMSE 0.1711 ± 0.0232).

Two more results hold for every model with an IVAR-weighted loss (B to E):

- Decoded posterior samples recover the uniform population of `alpha`: their spread is
  0.99 to 1.00 of the true one.
- The weight of the KL term has a principled value,
  `beta_kl = 2 / (N_pixels * mean IVAR)`, at which the objective is the ELBO of the true
  noise model (derivation under [Conventions](#conventions)). At that value the
  posterior widths of C, D and E are 0.99 to 1.01 of the exact posterior width.

### Limits

- Everything above is from the validation split. The test split has not been evaluated
  (see [The held-out test split](#the-held-out-test-split)).
- With three seeds, only the A to B step and the differences in IVAR response are beyond
  doubt.
- The toy is easy: one free parameter, strong lines, and noise that the flux itself
  reveals. A problem where the flux cannot reveal the noise level would test the
  encoder input harder.
- The models share hidden layers, not parameter counts. E and F produce twice as many
  outputs from the same 128-unit layer, so their deficit is not measured at matched
  capacity.
- Posterior intervals are somewhat too narrow even for the best models: the 90%
  intervals of C, D and E contain the truth 81% to 88% of the time.

Full tables, with uncertainties:
[A to E, both regimes](reports/results/model_comparison/combined/tables.md) and
[D, E and F](reports/results/model_comparison/weighted_output_gpu/tables.md).
Figures are in `reports/figures/vae/`.

### Notebooks

The three notebooks are the readable account of the study and are stored with their
outputs.

| Notebook | Contents |
|---|---|
| [00_data_and_benchmark_investigation.ipynb](00_data_and_benchmark_investigation.ipynb) | the toy problem and the analytical benchmark, before any network is trained |
| [01_vae_ablation_results.ipynb](01_vae_ablation_results.ipynb) | controls, pilots, the A to E ablation on both noise regimes, and Model F |
| [02_specific_vae_ablation_results.ipynb](02_specific_vae_ablation_results.ipynb) | wavelength-dependent noise only: A, D, E and F side by side, with Model F's flux-recovery diagnostics |

## Repository layout

```
configs/
  base.yaml                 architecture, optimizer, regularization, logging, W&B
  evaluation.yaml           evaluation settings shared by the oracle and every model
  data/                     one YAML per noise regime
  model/                    one YAML per model (A to F)
  experiments/              smoke test, controls, pilots, ablation, Model F runs
src/ivar_vae/
  config.py                 typed, validated configurations and their merging
  types.py                  Dataset, TrainBatch, EvalBatch, Normalization
  data.py                   spectral family, noise regimes, saved dataset directories
  analytical.py             weighted MLE and the exact truncated-normal posterior
  validation.py             numerical checks that must pass before training
  benchmarks.py             cached analytical references and sensitivity inputs
  representations.py        encoder inputs and decoder outputs
  models.py                 one configurable Equinox InfoVAE
  losses.py                 MSE, chi-squared, joint and weighted-channel losses, KL, MMD
  training.py               compiled steps, the training loop, checkpoint evaluation
  evaluation.py             model inference and the three tests
  metrics.py                every metric, in NumPy, shared by oracle and models
  comparison.py             cross-run tables, paired bootstrap, final figures
  experiments.py            experiment grids, manifests, the multi-GPU runner
  plotting.py               all figures; styles/scientific.mplstyle
  tracking.py               W&B and the record of the software environment
  checkpointing.py          models and resumable training state
scripts/                    thin command-line entry points (see below)
tests/                      one file per module
benchmarks/                 summaries of the analytical references per dataset and split
reports/figures/            pre-training figures; vae/<regime>/ holds the model figures
reports/results/            data_validation/, pilots/ and model_comparison/<regime>/
```

Two directories are produced locally and are not in the repository: `data/` (the saved
datasets) and `runs/` (one directory per training run). The notebooks read from `runs/`,
so executing them again requires the steps below first.

## Reproducing

### Install

Python 3.12 or later.

```bash
pip install -e ".[all]"
```

This installs the package with its training, notebook and test dependencies. For GPU
training, install the CUDA build of JAX as described in the JAX installation guide. The
runs reported here used Python 3.12, JAX 0.10, Equinox 0.13 and Optax 0.2.8.

Training logs to Weights & Biases by default, to the project and entity set under
`wandb` in `configs/base.yaml`. Change those to your own, or pass
`--wandb-mode disabled`. Everything is also written locally.

### Steps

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

# 5. The A to E comparison, from the saved evaluations
python scripts/compare_runs.py --dataset all --split val --models flux_only loss_ivar input_ivar weighted_input joint_ivar \
    --output reports/results/model_comparison/combined --figures-dir reports/figures/vae/combined

# 6. Model F: pilot, full runs, and the D/E/F comparison
python scripts/run_ablation.py --config configs/experiments/weighted_output_pilot.yaml --skip-completed --wandb-mode disabled
python scripts/run_ablation.py --config configs/experiments/weighted_output_extension.yaml --skip-completed --wandb-mode disabled
python scripts/compare_runs.py --dataset regional_snr --split val --models weighted_input joint_ivar weighted_output \
    --output reports/results/model_comparison/weighted_output --figures-dir reports/figures/vae/weighted_output

# 7. Model F again on CUDA, with the loss weight already chosen
JAX_PLATFORMS=cuda python scripts/run_ablation.py --config configs/experiments/weighted_output_gpu.yaml \
    --gpus 0,1 --jobs-per-gpu 2 --skip-completed --resume --wandb-mode disabled
```

`run_ablation.py` runs each configuration as its own `train.py` process, pinned to one
GPU, three at a time per GPU by default (`--gpus 0,1 --jobs-per-gpu 3`). It writes a
manifest under `runs/manifests/` with every run's model, dataset, seed, output directory,
overrides, exact command and status, so single runs can also be submitted to a batch
system. `--resume` continues interrupted runs from their last checkpoint.

### The experiments, in the order they were run

| File in `configs/experiments/` | Runs | Purpose |
|---|---|---|
| `smoke_test.yaml` | 5 | 100 steps of each of Models A to E |
| `clean_control.yaml` | 1 | Model A on noiseless spectra: can the network learn the family at all? |
| `constant_control.yaml` | 2 | Models A and B on constant IVAR: they must coincide |
| `regularization_pilot.yaml` | 8 | strength of the KL and MMD terms, on Model D and on the noiseless control |
| `joint_loss_pilot.yaml` | 3 | weight of the IVAR term in Model E |
| `primary_ablation.yaml` | 30 | Models A to E x two noise regimes x three seeds |
| `model_a_regularization_check.yaml` | 6 | Model A at stronger regularization, to check its deficit is not an artefact of the shared setting |
| `weighted_output_pilot.yaml` | 3 | weight of the IVAR term in Model F |
| `weighted_output_extension.yaml` | 3 | Model F on wavelength-dependent noise, seeds 42 to 44 |
| `weighted_output_gpu.yaml` | 3 | the same Model F runs on CUDA, saved under `runs/gpu/` |

Every hyperparameter was chosen on validation data, and each pilot config states its
selection rule. The chosen values are in `configs/base.yaml` (`beta_kl`, `lambda_mmd`)
and in the model configs for E and F (`gamma_ivar`).

### The held-out test split

The test split has been generated but **never evaluated**: no benchmark has been built
for it and no model has seen it. It is for the final comparison, once the models,
hyperparameters, training budget and evaluation definitions are frozen:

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
training budget, for every model and every metric.

### What a run writes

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

## Conventions

These fix the meaning of the numbers above.

### Objective

`L = L_rec + beta_kl * KL + lambda_mmd * MMD`

- Reconstruction terms are means over pixels and over the batch.
- The chi-squared term is divided by the mean training IVAR,
  `mean_i (w_i / w_bar) * r_i^2`. For constant IVAR this is exactly the mean squared
  error, which is what the A/B control tests.
- The KL divergence is summed over latent dimensions and averaged over the batch.
- The MMD uses the kernel `k(x, y) = exp(-|x - y|^2 / (2 * 2.0^2))` and the biased
  estimator, against fresh standard-normal samples of the batch size.
- Model E's flux term is weighted by the measured IVAR, never by the predicted one. Its
  IVAR weight, `gamma = 0.0003`, was the pilot value that left the flux inference
  closest to the oracle.
- Model F minimizes `MSE(y_hat, y) + gamma * MSE(w~_hat, w~)` with `y = x * w~`. Its
  IVAR output passes through a softplus, and flux is recovered for evaluation as
  `1 + y_hat / max(w~_hat, 0.001)`. Its `gamma = 0.033` is the ratio of the two targets'
  training variances, and gave the smallest gap to the oracle in a pilot over 0.01,
  0.033 and 0.1.
- The encoder's log-variance is clipped to [-20, 5] for numerical safety.

The coefficients depend on these normalizations and do not carry over to a loss that is
normalized differently. The InfoVAE loss in the `desisky` package, for example, uses half
the mean squared error, averages the KL over latent dimensions, weights the MMD by about
4 and uses a kernel bandwidth of `sqrt(2 / latent_dim)`.

### Why beta_kl = 2.45e-5

With `L_rec = mean_i (w_i / w_bar) * r_i^2`, the Gaussian log-likelihood of a spectrum is
`-(N_pixels * w_bar / 2) * L_rec`. The objective is therefore the negative ELBO of the
true noise model exactly when

```
beta_kl = 2 / (N_pixels * w_bar) = 2 / (256 * 318.2) = 2.45e-5
```

A larger value tempers the likelihood and should widen the learned posterior by
`sqrt(beta_kl / 2.45e-5)`; a smaller one should narrow it. The regularization pilot
confirmed this: at 0.4, 1 and 4 times this value, Model D's posterior width was 0.67,
1.04 and 2.00 times the exact one, against a predicted 0.64, 1 and 2.02. `lambda_mmd` is
kept at ten times `beta_kl`.

For Model A the mean squared error corresponds to assuming unit noise variance in every
pixel, so no single coefficient matches it to the true noise.

### Random numbers

Independent streams, each derived from one seed:

| Seed | Streams |
|---|---|
| `data_seed` (data configs) | `alpha`, noise levels, unit-normal noise, per split |
| training seed (`--seed`) | network initialization; minibatch order per epoch; latent noise and MMD prior samples per step |
| evaluation seed (`configs/evaluation.yaml`) | validation subset; exact-posterior draws; latent posterior and prior draws; sensitivity ensemble; bootstrap |

Training keys are functions of `(seed, stream, step or epoch)`, so models with the same
seed share initialization where their shapes agree, minibatch order and latent noise,
and a resumed run continues exactly. Evaluation draws depend only on the evaluation
seed, so every model and every checkpoint is scored on identical noise.

### Evaluation

- `alpha` of a decoded spectrum is its unweighted projection onto the family,
  `d . (F - b) / d . d`, never clipped to [0, 1].
- The point estimate compared with the oracle is the average of decoded posterior draws
  (64 during training, 256 for the final evaluation), not the decoder at the encoder
  mean.
- Population comparisons use one decoded posterior draw per spectrum, repeated 5 times.
- Line fluxes are integrated over the two halves of the spectrum and divided by the
  fixed theoretical total, never by their own sum.
- The effective S/N of a spectrum weights each pixel by how informative it is about
  `alpha`. Errors against S/N use ten logarithmic bins from 1 to 50; low, medium and
  high S/N mean effective S/N below 3, 3 to 10, and 10 or more.
- The IVAR-response test holds the flux fixed and changes only IVAR, in three ways: a
  smooth spectrum whose two lines favour different values of `alpha` (the IVAR ratio of
  the two halves is swept at a fixed total), an ensemble of 256 real noisy spectra (the
  ratio changed by 0.5 to 2 at a fixed total), and the same spectra with all IVAR scaled
  by 0.5 to 2. The same latent noise is used at every IVAR setting.
- Two uncertainties are reported for differences between models. Bootstrap intervals
  resample validation spectra with the trained networks held fixed. Welch's t-test
  across training seeds says whether a difference would survive retraining.

### Figures

- **Pre-training figures**: colour follows the quantity. Ink for intrinsic truth and
  theory, gray for observed flux and population histograms, blue for the unconstrained
  MLE, purple for the constrained MLE, orange for the Bayesian posterior mean, aqua for
  the exact posterior and its samples.
- **Model figures**: colour identifies the model (A blue, B orange, C aqua, D purple,
  E olive, F teal, each with its own marker). Analytical references are drawn in ink and
  gray: truth solid, Bayesian oracle dashed.
- Every dataset figure names what it is drawn from (model, noise regime, split, number
  of spectra, seed) in the caption line above its panels.

## Reproducibility and logging

- Every split draws `alpha`, the noise levels and the unit-normal noise from separate
  generators keyed on `(data_seed, split, stream)`. A split does not change when another
  split is resized.
- Saved splits carry a checksum that is verified on loading, and a benchmark refuses to
  load against data it was not built from.
- The noiseless spectrum and `alpha` never enter a training objective: a training step
  receives a `TrainBatch`, which has no field for them.
- Each run records its package versions, its resolved configuration and a checksum of
  the source and configs. The runs reported here predate the repository's first commit,
  so they carry that checksum and no commit hash; later runs record the commit as well.
- Training metrics are averaged over 100 steps, the three tests run on a fixed
  2,000-spectrum validation subset every epoch, and the per-run figures are logged every
  10 epochs. Checkpoints and predictions stay in `runs/` and are not uploaded to W&B.

Two implementation choices that affect how the code reads:

- Posterior moments use a stable quadrature, because SciPy's truncated normal returns
  negative variances when the maximum-likelihood estimate lies far outside the prior
  range.
- A whole training epoch is one compiled scan over the training step, not a Python loop
  of compiled steps. A test checks that the two are the same computation.
