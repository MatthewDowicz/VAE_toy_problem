# Model comparison

## Spectrum-dependent noise

Validation split, 10,000 spectra. Training seeds 42, 43, 44. Model entries are mean ± sample standard deviation over seeds.

### Table 1 — Intrinsic reconstruction accuracy (posterior-mean estimate)

| model | α RMSE ↓ | intrinsic flux RMSE ↓ | excess α MSE ↓ | oracle gap (MSE) ↓ | manifold RMSE ↓ |
|---|---|---|---|---|---|
| Bayesian oracle | 0.0646 | 0.0192 | 0 | 0 | 0 |
| A — Flux only | 0.0856 ± 0.0021 | 0.0641 ± 0.0008 | 0.003154 ± 0.000357 | 0.003231 ± 0.000256 | 0.0588 ± 0.0011 |
| B — IVAR loss | 0.0659 ± 0.0002 | 0.0197 ± 0.0001 | 0.000165 ± 0.000031 | 0.000178 ± 0.000021 | 0.0021 ± 0.0002 |
| C — Input IVAR | 0.0659 ± 0.0003 | 0.0197 ± 0.0001 | 0.000170 ± 0.000039 | 0.000166 ± 0.000036 | 0.0022 ± 0.0002 |
| D — Weighted input | 0.0658 ± 0.0004 | 0.0197 ± 0.0001 | 0.000150 ± 0.000059 | 0.000139 ± 0.000056 | 0.0021 ± 0.0001 |
| E — Joint IVAR | 0.0665 ± 0.0009 | 0.0205 ± 0.0003 | 0.000243 ± 0.000117 | 0.000240 ± 0.000137 | 0.0054 ± 0.0001 |

### Table 2 — Reconstruction accuracy by effective S/N

| model | low S/N α RMSE ↓ | medium S/N α RMSE ↓ | high S/N α RMSE ↓ |
|---|---|---|---|
| Bayesian oracle | 0.1139 | 0.0406 | 0.0114 |
| A — Flux only | 0.1544 ± 0.0042 | 0.0445 ± 0.0003 | 0.0132 ± 0.0007 |
| B — IVAR loss | 0.1160 ± 0.0003 | 0.0414 ± 0.0003 | 0.0121 ± 0.0005 |
| C — Input IVAR | 0.1160 ± 0.0006 | 0.0417 ± 0.0002 | 0.0124 ± 0.0005 |
| D — Weighted input | 0.1158 ± 0.0007 | 0.0414 ± 0.0005 | 0.0122 ± 0.0004 |
| E — Joint IVAR | 0.1172 ± 0.0016 | 0.0415 ± 0.0002 | 0.0124 ± 0.0009 |

### Table 3a — Intrinsic population recovery: decoded posterior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ | dispersion ratio, low S/N → 1 | 90% interval coverage | posterior std / exact |
|---|---|---|---|---|---|---|---|---|
| Exact posterior samples | 0.0038 | 0.998 | 0 | 0 | 0 | 1.007 | 0.899 | 1 |
| A — Flux only | 0.0071 ± 0.0001 | 1.026 ± 0.012 | 0.0592 ± 0.0010 | 0.0438 ± 0.0048 | 0.0734 ± 0.0099 | 1.125 ± 0.023 | 0.514 ± 0.008 | 0.42 ± 0.01 |
| B — IVAR loss | 0.0041 ± 0.0005 | 0.991 ± 0.005 | 0.0022 ± 0.0002 | 0.0109 ± 0.0046 | 0.0046 ± 0.0024 | 0.988 ± 0.007 | 0.844 ± 0.025 | 0.94 ± 0.04 |
| C — Input IVAR | 0.0075 ± 0.0017 | 0.995 ± 0.008 | 0.0023 ± 0.0002 | 0.0241 ± 0.0011 | 0.0047 ± 0.0033 | 1.000 ± 0.003 | 0.870 ± 0.017 | 1.00 ± 0.01 |
| D — Weighted input | 0.0038 ± 0.0011 | 0.990 ± 0.002 | 0.0022 ± 0.0001 | 0.0033 ± 0.0019 | 0.0040 ± 0.0020 | 0.987 ± 0.008 | 0.875 ± 0.009 | 1.00 ± 0.02 |
| E — Joint IVAR | 0.0042 ± 0.0010 | 0.999 ± 0.008 | 0.0055 ± 0.0001 | 0.0232 ± 0.0095 | 0.0065 ± 0.0020 | 1.013 ± 0.029 | 0.881 ± 0.012 | 1.01 ± 0.02 |

### Table 3b — Intrinsic population recovery: decoded prior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ |
|---|---|---|---|---|---|
| Intrinsic truth (this sample) | 0.0034 | 0.995 | 0 | 0 | 0 |
| A — Flux only | 0.0373 ± 0.0105 | 1.139 ± 0.032 | 0.0747 ± 0.0007 | 0.1344 ± 0.0147 | 0.0957 ± 0.0077 |
| B — IVAR loss | 0.0148 ± 0.0006 | 0.967 ± 0.002 | 0.0022 ± 0.0002 | 0.0215 ± 0.0110 | 0.0047 ± 0.0024 |
| C — Input IVAR | 0.0204 ± 0.0031 | 0.971 ± 0.005 | 0.0023 ± 0.0002 | 0.0498 ± 0.0067 | 0.0046 ± 0.0033 |
| D — Weighted input | 0.0112 ± 0.0025 | 0.973 ± 0.007 | 0.0022 ± 0.0001 | 0.0060 ± 0.0021 | 0.0039 ± 0.0019 |
| E — Joint IVAR | 0.0178 ± 0.0041 | 1.000 ± 0.055 | 0.0056 ± 0.0002 | 0.0523 ± 0.0393 | 0.0073 ± 0.0018 |

### Table 4 — IVAR utilization

| model | absolute sensitivity RMSE ↓ | centred response RMSE ↓ | response amplitude | ensemble response gain → 1 | ensemble centred response RMSE ↓ | log-std slope vs IVAR scale |
|---|---|---|---|---|---|---|
| Bayesian oracle | 0 | 0 | 0.554 | 1 | 0 | -0.500 |
| A — Flux only | 0.1985 ± 0.0002 | 0.1983 ± 0.0000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.01103 ± 0.00000 | 0.000 ± 0.000 |
| B — IVAR loss | 0.1984 ± 0.00004 | 0.1983 ± 0.0000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.01103 ± 0.00000 | 0.000 ± 0.000 |
| C — Input IVAR | 0.1986 ± 0.0005 | 0.1984 ± 0.0004 | -0.000 ± 0.001 | 0.001 ± 0.002 | 0.01200 ± 0.00039 | -0.443 ± 0.009 |
| D — Weighted input | 0.2061 ± 0.0031 | 0.2061 ± 0.0031 | 0.957 ± 0.012 | 0.431 ± 0.025 | 0.09726 ± 0.00368 | -0.463 ± 0.002 |
| E — Joint IVAR | 0.2373 ± 0.0164 | 0.2374 ± 0.0162 | 1.071 ± 0.107 | 0.465 ± 0.063 | 0.10174 ± 0.00278 | -0.460 ± 0.019 |

### Table 5 — Pairwise ablation: new model minus previous model

| comparison | change | α RMSE: old → new | Δ α MSE [95% CI] | Δ posterior-sample W1 [95% CI] | Δ ensemble response MSE [95% CI] |
|---|---|---|---|---|---|
| A → B | weight the loss by IVAR | 0.0856 → 0.0659 | -0.002989 [-0.003267, -0.002708] | -0.0030 [-0.0060, -0.0006] | +0.0000000 [+0.0000000, +0.0000000] |
| B → C | give IVAR to the encoder | 0.0659 → 0.0659 | +0.000005 [-0.000040, +0.000049] | +0.0036 [-0.0006, +0.0064] | +0.0000225 [+0.0000161, +0.0000295] |
| C → D | weight the input flux by IVAR | 0.0659 → 0.0658 | -0.000020 [-0.000074, +0.000035] | -0.0038 [-0.0067, +0.0007] | +0.0093251 [+0.0089577, +0.0097010] |
| D → E | also reconstruct IVAR | 0.0658 → 0.0665 | +0.000093 [+0.000066, +0.000120] | +0.0004 [-0.0006, +0.0016] | +0.0008879 [+0.0007143, +0.0011305] |

### Supporting — Ablation steps against training-seed variability

| comparison | α RMSE: range over seeds, old → new | Δ α RMSE (Welch p) | oracle gap (MSE × 10⁴): range over seeds, old → new | Δ oracle gap (MSE × 10⁴) (Welch p) | ensemble response RMSE (× 10³): range over seeds, old → new | Δ ensemble response RMSE (× 10³) (Welch p) |
|---|---|---|---|---|---|---|
| A → B | 0.0833–0.0873 → 0.0657–0.0661 | -0.0197 (0.003) | 29.38–34.11 → 1.66–2.02 | -30.53 (0.002) | 11.03–11.03 → 11.03–11.03 | +0.00 (n/a) |
| B → C | 0.0657–0.0661 → 0.0657–0.0663 | +0.0000 (0.866) | 1.66–2.02 → 1.44–2.07 | -0.12 (0.641) | 11.03–11.03 → 11.55–12.29 | +0.97 (0.051) |
| C → D | 0.0657–0.0663 → 0.0655–0.0663 | -0.0002 (0.648) | 1.44–2.07 → 0.98–2.02 | -0.27 (0.527) | 11.55–12.29 → 93.24–100.46 | +85.26 (<0.001) |
| D → E | 0.0655–0.0663 → 0.0658–0.0675 | +0.0007 (0.306) | 0.98–2.02 → 1.44–3.97 | +1.01 (0.330) | 93.24–100.46 → 98.59–103.85 | +4.48 (0.173) |

### Supporting — Posterior calibration by effective S/N

| model | 90% coverage, low S/N | 90% coverage, medium S/N | 90% coverage, high S/N | std / exact, low S/N | std / exact, medium S/N | std / exact, high S/N |
|---|---|---|---|---|---|---|
| Exact posterior | 0.899 | 0.899 | 0.899 | 1 | 1 | 1 |
| A — Flux only | 0.109 ± 0.004 | 0.384 ± 0.009 | 0.881 ± 0.014 | 0.10 ± 0.004 | 0.32 ± 0.004 | 1.32 ± 0.01 |
| B — IVAR loss | 0.868 ± 0.014 | 0.865 ± 0.011 | 0.812 ± 0.042 | 0.95 ± 0.04 | 0.95 ± 0.04 | 0.93 ± 0.06 |
| C — Input IVAR | 0.891 ± 0.015 | 0.886 ± 0.007 | 0.844 ± 0.053 | 0.99 ± 0.04 | 0.97 ± 0.02 | 1.02 ± 0.02 |
| D — Weighted input | 0.884 ± 0.016 | 0.881 ± 0.006 | 0.865 ± 0.033 | 0.99 ± 0.03 | 0.98 ± 0.02 | 1.03 ± 0.01 |
| E — Joint IVAR | 0.898 ± 0.012 | 0.889 ± 0.010 | 0.865 ± 0.016 | 0.99 ± 0.03 | 0.98 ± 0.03 | 1.08 ± 0.11 |

### Supporting — Latent usage and IVAR reconstruction

| model | KL, most used dimension | KL, second dimension | KL, third dimension | KL, fourth dimension | KL, total | posterior std, min | IVAR log RMSE (E) |
|---|---|---|---|---|---|---|---|
| A — Flux only | 3.39 ± 0.02 | 2.34 ± 0.02 | 2.29 ± 0.02 | 2.27 ± 0.04 | 10.31 ± 0.05 | 0.0060 ± 0.0033 | n/a |
| B — IVAR loss | 2.31 ± 0.05 | 0.00 ± 0.00008 | 0.00 ± 0.00005 | 0.00 ± 0.00007 | 2.31 ± 0.05 | 0.0124 ± 0.0010 | n/a |
| C — Input IVAR | 2.26 ± 0.01 | 0.00 ± 0.00002 | 0.00 ± 0.00005 | 0.00 ± 0.00003 | 2.26 ± 0.01 | 0.0130 ± 0.0007 | n/a |
| D — Weighted input | 2.22 ± 0.01 | 0.00 ± 0.0002 | 0.00 ± 0.00006 | 0.00 ± 0.00005 | 2.22 ± 0.01 | 0.0114 ± 0.0006 | n/a |
| E — Joint IVAR | 2.35 ± 0.09 | 2.27 ± 0.07 | 0.00 ± 0.001 | 0.00 ± 0.0007 | 4.62 ± 0.17 | 0.0082 ± 0.0046 | 0.0475 ± 0.0082 |

## Wavelength-dependent noise

Validation split, 10,000 spectra. Training seeds 42, 43, 44. Model entries are mean ± sample standard deviation over seeds.

### Table 1 — Intrinsic reconstruction accuracy (posterior-mean estimate)

| model | α RMSE ↓ | intrinsic flux RMSE ↓ | excess α MSE ↓ | oracle gap (MSE) ↓ | manifold RMSE ↓ |
|---|---|---|---|---|---|
| Bayesian oracle | 0.0399 | 0.0118 | 0 | 0 | 0 |
| A — Flux only | 0.0841 ± 0.0032 | 0.0687 ± 0.0003 | 0.005492 ± 0.000536 | 0.005522 ± 0.000441 | 0.0640 ± 0.0006 |
| B — IVAR loss | 0.0428 ± 0.0002 | 0.0129 ± 0.0001 | 0.000244 ± 0.000016 | 0.000266 ± 0.000018 | 0.0022 ± 0.0001 |
| C — Input IVAR | 0.0425 ± 0.0007 | 0.0128 ± 0.0002 | 0.000214 ± 0.000056 | 0.000241 ± 0.000047 | 0.0024 ± 0.0001 |
| D — Weighted input | 0.0410 ± 0.00005 | 0.0124 ± 0.00001 | 0.000089 ± 0.000004 | 0.000090 ± 0.000011 | 0.0022 ± 0.0001 |
| E — Joint IVAR | 0.0416 ± 0.0003 | 0.0131 ± 0.0001 | 0.000138 ± 0.000023 | 0.000133 ± 0.000029 | 0.0043 ± 0.0001 |

### Table 2 — Reconstruction accuracy by effective S/N

| model | low S/N α RMSE ↓ | medium S/N α RMSE ↓ | high S/N α RMSE ↓ |
|---|---|---|---|
| Bayesian oracle | 0.0966 | 0.0392 | 0.0118 |
| A — Flux only | 0.1464 ± 0.0071 | 0.0863 ± 0.0024 | 0.0642 ± 0.0026 |
| B — IVAR loss | 0.1020 ± 0.0009 | 0.0426 ± 0.0002 | 0.0144 ± 0.0002 |
| C — Input IVAR | 0.1019 ± 0.0012 | 0.0413 ± 0.0004 | 0.0147 ± 0.0020 |
| D — Weighted input | 0.0988 ± 0.0006 | 0.0400 ± 0.0003 | 0.0133 ± 0.0009 |
| E — Joint IVAR | 0.1001 ± 0.0006 | 0.0403 ± 0.0004 | 0.0141 ± 0.0011 |

### Table 3a — Intrinsic population recovery: decoded posterior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ | dispersion ratio, low S/N → 1 | 90% interval coverage | posterior std / exact |
|---|---|---|---|---|---|---|---|---|
| Exact posterior samples | 0.0033 | 0.996 | 0 | 0 | 0 | 1.009 | 0.899 | 1 |
| A — Flux only | 0.0072 ± 0.0028 | 1.030 ± 0.010 | 0.0643 ± 0.0006 | 0.0484 ± 0.0060 | 0.0697 ± 0.0032 | 1.135 ± 0.014 | 0.380 ± 0.008 | 0.67 ± 0.02 |
| B — IVAR loss | 0.0046 ± 0.0014 | 0.998 ± 0.004 | 0.0022 ± 0.0001 | 0.0166 ± 0.0020 | 0.0036 ± 0.0007 | 1.002 ± 0.005 | 0.791 ± 0.024 | 0.92 ± 0.04 |
| C — Input IVAR | 0.0059 ± 0.0020 | 0.992 ± 0.002 | 0.0024 ± 0.0001 | 0.0140 ± 0.0057 | 0.0044 ± 0.0019 | 0.995 ± 0.011 | 0.811 ± 0.053 | 0.99 ± 0.02 |
| D — Weighted input | 0.0034 ± 0.0013 | 0.992 ± 0.007 | 0.0022 ± 0.0001 | 0.0031 ± 0.0040 | 0.0037 ± 0.0009 | 0.981 ± 0.010 | 0.847 ± 0.021 | 0.99 ± 0.01 |
| E — Joint IVAR | 0.0038 ± 0.0016 | 0.993 ± 0.011 | 0.0044 ± 0.0002 | 0.0071 ± 0.0036 | 0.0077 ± 0.0019 | 0.985 ± 0.006 | 0.827 ± 0.026 | 1.00 ± 0.01 |

### Table 3b — Intrinsic population recovery: decoded prior samples

| model | Wasserstein-1 ↓ | dispersion ratio → 1 | manifold RMSE ↓ | outside [0, 1] ↓ | line-flux sum RMSE ↓ |
|---|---|---|---|---|---|
| Intrinsic truth (this sample) | 0.0034 | 0.995 | 0 | 0 | 0 |
| A — Flux only | 0.0315 ± 0.0069 | 1.136 ± 0.020 | 0.0678 ± 0.0017 | 0.1341 ± 0.0096 | 0.0688 ± 0.0038 |
| B — IVAR loss | 0.0191 ± 0.0023 | 0.968 ± 0.004 | 0.0022 ± 0.0001 | 0.0448 ± 0.0058 | 0.0038 ± 0.0004 |
| C — Input IVAR | 0.0200 ± 0.0003 | 0.970 ± 0.011 | 0.0024 ± 0.0001 | 0.0447 ± 0.0177 | 0.0046 ± 0.0018 |
| D — Weighted input | 0.0109 ± 0.0028 | 0.975 ± 0.003 | 0.0022 ± 0.0001 | 0.0053 ± 0.0064 | 0.0037 ± 0.0008 |
| E — Joint IVAR | 0.0120 ± 0.0009 | 0.975 ± 0.007 | 0.0044 ± 0.0002 | 0.0127 ± 0.0043 | 0.0087 ± 0.0030 |

### Table 4 — IVAR utilization

| model | absolute sensitivity RMSE ↓ | centred response RMSE ↓ | response amplitude | ensemble response gain → 1 | ensemble centred response RMSE ↓ | log-std slope vs IVAR scale |
|---|---|---|---|---|---|---|
| Bayesian oracle | 0 | 0 | 0.554 | 1 | 0 | -0.500 |
| A — Flux only | 0.1985 ± 0.0003 | 0.1983 ± 0.0000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00439 ± 0.00000 | 0.000 ± 0.000 |
| B — IVAR loss | 0.2081 ± 0.0062 | 0.1983 ± 0.0000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.00439 ± 0.00000 | 0.000 ± 0.000 |
| C — Input IVAR | 0.0232 ± 0.0008 | 0.0233 ± 0.0071 | 0.490 ± 0.009 | 0.921 ± 0.049 | 0.00202 ± 0.00017 | -0.488 ± 0.014 |
| D — Weighted input | 0.0073 ± 0.0031 | 0.0063 ± 0.0019 | 0.544 ± 0.008 | 1.000 ± 0.022 | 0.00068 ± 0.00011 | -0.486 ± 0.010 |
| E — Joint IVAR | 0.0137 ± 0.0026 | 0.0133 ± 0.0047 | 0.556 ± 0.023 | 0.997 ± 0.025 | 0.00140 ± 0.00014 | -0.495 ± 0.011 |

### Table 5 — Pairwise ablation: new model minus previous model

| comparison | change | α RMSE: old → new | Δ α MSE [95% CI] | Δ posterior-sample W1 [95% CI] | Δ ensemble response MSE [95% CI] |
|---|---|---|---|---|---|
| A → B | weight the loss by IVAR | 0.0842 → 0.0428 | -0.005248 [-0.005544, -0.004955] | -0.0029 [-0.0057, -0.0007] | +0.0000000 [+0.0000000, +0.0000000] |
| B → C | give IVAR to the encoder | 0.0428 → 0.0425 | -0.000030 [-0.000069, +0.000013] | +0.0013 [+0.0003, +0.0021] | -0.0000152 [-0.0000231, -0.0000092] |
| C → D | weight the input flux by IVAR | 0.0425 → 0.0410 | -0.000125 [-0.000173, -0.000082] | -0.0025 [-0.0042, +0.0007] | -0.0000036 [-0.0000063, -0.0000020] |
| D → E | also reconstruct IVAR | 0.0410 → 0.0416 | +0.000048 [+0.000036, +0.000061] | +0.0006 [-0.0014, +0.0024] | +0.0000015 [+0.0000012, +0.0000019] |

### Supporting — Ablation steps against training-seed variability

| comparison | α RMSE: range over seeds, old → new | Δ α RMSE (Welch p) | oracle gap (MSE × 10⁴): range over seeds, old → new | Δ oracle gap (MSE × 10⁴) (Welch p) | ensemble response RMSE (× 10³): range over seeds, old → new | Δ ensemble response RMSE (× 10³) (Welch p) |
|---|---|---|---|---|---|---|
| A → B | 0.0809–0.0873 → 0.0427–0.0430 | -0.0413 (0.002) | 50.80–59.63 → 2.54–2.86 | -52.56 (0.002) | 4.39–4.39 → 4.39–4.39 | +0.00 (n/a) |
| B → C | 0.0427–0.0430 → 0.0418–0.0431 | -0.0004 (0.456) | 2.54–2.86 → 1.88–2.72 | -0.25 (0.463) | 4.39–4.39 → 1.85–2.18 | -2.37 (0.002) |
| C → D | 0.0418–0.0431 → 0.0409–0.0410 | -0.0015 (0.059) | 1.88–2.72 → 0.80–1.01 | -1.52 (0.026) | 1.85–2.18 → 0.56–0.75 | -1.33 (<0.001) |
| D → E | 0.0409–0.0410 → 0.0413–0.0418 | +0.0006 (0.060) | 0.80–1.01 → 1.00–1.53 | +0.43 (0.108) | 0.56–0.75 → 1.31–1.56 | +0.72 (0.002) |

### Supporting — Posterior calibration by effective S/N

| model | 90% coverage, low S/N | 90% coverage, medium S/N | 90% coverage, high S/N | std / exact, low S/N | std / exact, medium S/N | std / exact, high S/N |
|---|---|---|---|---|---|---|
| Exact posterior | 0.899 | 0.899 | 0.899 | 1 | 1 | 1 |
| A — Flux only | 0.107 ± 0.007 | 0.245 ± 0.004 | 0.506 ± 0.013 | 0.12 ± 0.01 | 0.32 ± 0.01 | 1.14 ± 0.02 |
| B — IVAR loss | 0.834 ± 0.006 | 0.778 ± 0.014 | 0.790 ± 0.035 | 0.92 ± 0.01 | 0.86 ± 0.03 | 0.96 ± 0.06 |
| C — Input IVAR | 0.864 ± 0.024 | 0.877 ± 0.010 | 0.766 ± 0.083 | 0.98 ± 0.04 | 0.99 ± 0.01 | 0.99 ± 0.03 |
| D — Weighted input | 0.871 ± 0.019 | 0.879 ± 0.008 | 0.825 ± 0.043 | 0.99 ± 0.05 | 0.99 ± 0.02 | 1.00 ± 0.01 |
| E — Joint IVAR | 0.892 ± 0.004 | 0.881 ± 0.014 | 0.785 ± 0.043 | 1.00 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.02 |

### Supporting — Latent usage and IVAR reconstruction

| model | KL, most used dimension | KL, second dimension | KL, third dimension | KL, fourth dimension | KL, total | posterior std, min | IVAR log RMSE (E) |
|---|---|---|---|---|---|---|---|
| A — Flux only | 3.35 ± 0.04 | 2.62 ± 0.03 | 2.56 ± 0.01 | 2.51 ± 0.02 | 11.05 ± 0.06 | 0.0033 ± 0.0003 | n/a |
| B — IVAR loss | 2.72 ± 0.05 | 0.00 ± 0.0006 | 0.00 ± 0.0004 | 0.00 ± 0.0002 | 2.73 ± 0.05 | 0.0125 ± 0.0029 | n/a |
| C — Input IVAR | 2.64 ± 0.02 | 0.00 ± 0.0002 | 0.00 ± 0.00008 | 0.00 ± 0.00004 | 2.64 ± 0.02 | 0.0122 ± 0.0008 | n/a |
| D — Weighted input | 2.59 ± 0.02 | 0.00 ± 0.0002 | 0.00 ± 0.00004 | 0.00 ± 0.00003 | 2.59 ± 0.02 | 0.0084 ± 0.0008 | n/a |
| E — Joint IVAR | 2.59 ± 0.02 | 1.98 ± 0.002 | 1.95 ± 0.02 | 0.00 ± 0.00007 | 6.53 ± 0.03 | 0.0090 ± 0.0025 | 0.0938 ± 0.0106 |
