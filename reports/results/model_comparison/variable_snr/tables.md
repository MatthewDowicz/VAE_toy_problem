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
