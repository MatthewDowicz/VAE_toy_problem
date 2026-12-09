# Model comparison

## Wavelength-dependent noise

Validation split, 10,000 spectra. Training seeds 42, 43, 44. Model entries are mean ± sample standard deviation over seeds.

### Table 1 — Intrinsic reconstruction accuracy (posterior-mean estimate)

| model | α RMSE ↓ | intrinsic flux RMSE ↓ | excess α MSE ↓ | oracle gap (MSE) ↓ | manifold RMSE ↓ |
|---|---|---|---|---|---|
| Bayesian oracle | 0.0399 | 0.0118 | 0 | 0 | 0 |
| D — Weighted input | 0.0410 ± 0.00005 | 0.0124 ± 0.00001 | 0.000089 ± 0.000004 | 0.000090 ± 0.000011 | 0.0022 ± 0.0001 |
| E — Joint IVAR | 0.0416 ± 0.0003 | 0.0131 ± 0.0001 | 0.000138 ± 0.000023 | 0.000133 ± 0.000029 | 0.0043 ± 0.0001 |
| F — Weighted input and output | 0.1816 ± 0.0253 | 0.2135 ± 0.0191 | 0.031833 ± 0.009564 | 0.031804 ± 0.009514 | 0.2066 ± 0.0179 |

### Table 2 — Reconstruction accuracy by effective S/N

| model | low S/N α RMSE ↓ | medium S/N α RMSE ↓ | high S/N α RMSE ↓ |
|---|---|---|---|
| Bayesian oracle | 0.0966 | 0.0392 | 0.0118 |
| D — Weighted input | 0.0988 ± 0.0006 | 0.0400 ± 0.0003 | 0.0133 ± 0.0009 |
| E — Joint IVAR | 0.1001 ± 0.0006 | 0.0403 ± 0.0004 | 0.0141 ± 0.0011 |
| F — Weighted input and output | 0.3623 ± 0.0983 | 0.1930 ± 0.0133 | 0.1060 ± 0.0142 |

### Table 3a — Intrinsic population recovery: decoded posterior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ | dispersion ratio, low S/N → 1 | 90% interval coverage | posterior std / exact |
|---|---|---|---|---|---|---|---|---|
| Exact posterior samples | 0.0033 | 0.996 | 0 | 0 | 0 | 1.009 | 0.899 | 1 |
| D — Weighted input | 0.0034 ± 0.0013 | 0.992 ± 0.007 | 0.0022 ± 0.0001 | 0.0031 ± 0.0040 | 0.0037 ± 0.0009 | 0.981 ± 0.010 | 0.847 ± 0.021 | 0.99 ± 0.01 |
| E — Joint IVAR | 0.0038 ± 0.0016 | 0.993 ± 0.011 | 0.0044 ± 0.0002 | 0.0071 ± 0.0036 | 0.0077 ± 0.0019 | 0.985 ± 0.006 | 0.827 ± 0.026 | 1.00 ± 0.01 |
| F — Weighted input and output | 0.0769 ± 0.0307 | 1.389 ± 0.124 | 0.2829 ± 0.0346 | 0.0561 ± 0.0129 | 0.6888 ± 0.0478 | 2.257 ± 0.103 | 0.719 ± 0.100 | 3.56 ± 0.51 |

### Table 3b — Intrinsic population recovery: decoded prior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ |
|---|---|---|---|---|---|
| Intrinsic truth (this sample) | 0.0034 | 0.995 | 0 | 0 | 0 |
| D — Weighted input | 0.0109 ± 0.0028 | 0.975 ± 0.003 | 0.0022 ± 0.0001 | 0.0053 ± 0.0064 | 0.0037 ± 0.0008 |
| E — Joint IVAR | 0.0120 ± 0.0009 | 0.975 ± 0.007 | 0.0044 ± 0.0002 | 0.0127 ± 0.0043 | 0.0087 ± 0.0030 |
| F — Weighted input and output | 1.4023 ± 0.5703 | 25.636 ± 9.754 | 2.6466 ± 0.9549 | 0.1962 ± 0.0324 | 14.7017 ± 5.5308 |

### Table 4 — IVAR utilization

| model | absolute sensitivity RMSE ↓ | centred response RMSE ↓ | response amplitude | ensemble response gain → 1 | ensemble centred response RMSE ↓ | log-std slope vs IVAR scale |
|---|---|---|---|---|---|---|
| Bayesian oracle | 0 | 0 | 0.554 | 1 | 0 | -0.500 |
| D — Weighted input | 0.0073 ± 0.0031 | 0.0063 ± 0.0019 | 0.544 ± 0.008 | 1.000 ± 0.022 | 0.00068 ± 0.00011 | -0.486 ± 0.010 |
| E — Joint IVAR | 0.0137 ± 0.0026 | 0.0133 ± 0.0047 | 0.556 ± 0.023 | 0.997 ± 0.025 | 0.00140 ± 0.00014 | -0.495 ± 0.011 |
| F — Weighted input and output | 0.1437 ± 0.1076 | 0.1001 ± 0.0863 | 0.403 ± 0.289 | 0.549 ± 0.223 | 0.03095 ± 0.01056 | -0.896 ± 0.121 |

### Table 5 — Pairwise ablation: new model minus previous model

| comparison | change | α RMSE: old → new | Δ α MSE [95% CI] | Δ posterior-sample W1 [95% CI] | Δ ensemble response MSE [95% CI] |
|---|---|---|---|---|---|
| D → E | also reconstruct IVAR | 0.0410 → 0.0416 | +0.000048 [+0.000036, +0.000061] | +0.0006 [-0.0014, +0.0024] | +0.0000015 [+0.0000012, +0.0000019] |
| D → F | reconstruct weighted flux and IVAR | 0.0410 → 0.1828 | +0.031744 [+0.030447, +0.033007] | +0.0726 [+0.0661, +0.0776] | +0.0010316 [+0.0008356, +0.0012377] |
| E → F | switch to weighted flux and linear IVAR targets | 0.0416 → 0.1828 | +0.031696 [+0.030416, +0.033065] | +0.0721 [+0.0669, +0.0765] | +0.0010301 [+0.0008353, +0.0012416] |

### Supporting — Ablation steps against training-seed variability

| comparison | α RMSE: range over seeds, old → new | Δ α RMSE (Welch p) | oracle gap (MSE × 10⁴): range over seeds, old → new | Δ oracle gap (MSE × 10⁴) (Welch p) | ensemble response RMSE (× 10³): range over seeds, old → new | Δ ensemble response RMSE (× 10³) (Welch p) |
|---|---|---|---|---|---|---|
| D → E | 0.0409–0.0410 → 0.0413–0.0418 | +0.0006 (0.060) | 0.80–1.01 → 1.00–1.53 | +0.43 (0.108) | 0.56–0.75 → 1.31–1.56 | +0.72 (0.002) |
| D → F | 0.0409–0.0410 → 0.1656–0.2108 | +0.1407 (0.011) | 0.80–1.01 → 258.29–427.75 | +317.14 (0.029) | 0.56–0.75 → 23.23–42.98 | +30.27 (0.038) |
| E → F | 0.0413–0.0418 → 0.1656–0.2108 | +0.1401 (0.011) | 1.00–1.53 → 258.29–427.75 | +316.71 (0.029) | 1.31–1.56 → 23.23–42.98 | +29.55 (0.040) |

### Supporting — Posterior calibration by effective S/N

| model | 90% coverage, low S/N | 90% coverage, medium S/N | 90% coverage, high S/N | std / exact, low S/N | std / exact, medium S/N | std / exact, high S/N |
|---|---|---|---|---|---|---|
| Exact posterior | 0.899 | 0.899 | 0.899 | 1 | 1 | 1 |
| D — Weighted input | 0.871 ± 0.019 | 0.879 ± 0.008 | 0.825 ± 0.043 | 0.99 ± 0.05 | 0.99 ± 0.02 | 1.00 ± 0.01 |
| E — Joint IVAR | 0.892 ± 0.004 | 0.881 ± 0.014 | 0.785 ± 0.043 | 1.00 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.02 |
| F — Weighted input and output | 0.848 ± 0.073 | 0.759 ± 0.024 | 0.672 ± 0.175 | 5.70 ± 1.02 | 4.17 ± 0.66 | 2.47 ± 1.09 |

### Supporting — Latent usage and IVAR reconstruction

| model | KL, most used dimension | KL, second dimension | KL, third dimension | KL, fourth dimension | KL, total | posterior std, min | IVAR log RMSE |
|---|---|---|---|---|---|---|---|
| D — Weighted input | 2.59 ± 0.02 | 0.00 ± 0.0002 | 0.00 ± 0.00004 | 0.00 ± 0.00003 | 2.59 ± 0.02 | 0.0084 ± 0.0008 | n/a |
| E — Joint IVAR | 2.59 ± 0.02 | 1.98 ± 0.002 | 1.95 ± 0.02 | 0.00 ± 0.00007 | 6.53 ± 0.03 | 0.0090 ± 0.0025 | 0.0938 ± 0.0106 |
| F — Weighted input and output | 3.22 ± 0.04 | 3.18 ± 0.02 | 2.01 ± 0.58 | 0.44 ± 0.75 | 8.85 ± 0.13 | 0.0021 ± 0.0003 | 0.4122 ± 0.0237 |

### Supporting — IVAR reconstruction accuracy

| model | log IVAR RMSE ↓ | mean absolute relative IVAR error ↓ |
|---|---|---|
| D — Weighted input | n/a | n/a |
| E — Joint IVAR | 0.0938 ± 0.0106 | 0.0703 ± 0.0056 |
| F — Weighted input and output | 0.4122 ± 0.0237 | 0.3276 ± 0.0317 |

### Supporting — Stability of Model F flux recovery

| decoded spectra | minimum predicted normalized IVAR | pixels below IVAR floor (%) | nonfinite flux pixels (%) | maximum |recovered flux − continuum| |
|---|---|---|---|---|
| Decoder at posterior latent mean | 0.00881 | 0 | 0 | 3.755 |
| Decoded posterior draws | 0.000523 | 0.0006803 | 0 | 96.81 |
| Decoded prior draws | 1.11e-06 | 1.672 | 0 | 745.5 |
